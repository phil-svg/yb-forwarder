# @version 0.4.3
"""
@title ScrvUSDController (net-pressure controller paying scrvUSD)
@author Draft, not written or reviewed by Yield Basis
@license GNU Affero General Public License v3.0
@notice Sits between the FeeSplitter and the FeeDistributor. Keeps a DAO-set fraction of
        incoming LT fees, converts it into a crvUSD reserve and runs a PID control loop on the
        aggregate crvUSD net pressure of a DAO-selected set of YB pools. The output
        is a crvUSD/second rate paid out of the reserve into scrvUSD, whose deposits are
        the "sink" that relieves the pressure. The rest of the fees is forwarded to the
        FeeDistributor, which is then poked - whether or not the controller's own step works.
@dev Control loop, per step (dt in years), all 1e18 fixed point:
       pressure     = max(0, sum of net pressure) / sum of half-TVL   (oracle-priced)
       sink         = crvUSD deposited in scrvUSD / sum of half-TVL   (time-weighted, read off
                                                                       the vault's share price)
       error        = pressure - sink                                 (coverage gap)
       integral    += error * dt           clamped to [0, max_integral]
       d_pressure   = max(0, d(pressure)/dt)                          (rising only)
       target       = min(feedforward_gain*pressure + kp*error
                          + ki*integral + kd*d_pressure, sink_cap)     (signed; may be < 0)
       offer        = max(1, dead_band + target / sink_per_offer)      (APR multiple, floored 1x)
       bonus_apr    = (offer - 1) * market_rate                        (0 when no sink is wanted)
       rate         = bonus_apr * staked_value / seconds_per_year     (crvUSD/sec)
     Gains/params are DAO-settable storage (not constants). The reserve is just this
     contract's crvUSD balance; every step pays the elapsed time out of it, at the smaller
     of the rate set at its start and the rate found at its end, capped to what is there
     and to max_pay_time, so depletion or a missing trigger stops the stream.
"""
from ethereum.ercs import IERC20
from snekmate.auth import ownable
from snekmate.utils import math


initializes: ownable
exports: (ownable.owner, ownable.transfer_ownership)


# Mirrors YBNetPressure.PressureTvl (returned by net_pressure_and_tvl).
struct PressureTvl:
    net_pressure: int256
    half_tvl: uint256


interface CryptoPool:
    def exchange(i: uint256, j: uint256, dx: uint256, min_dy: uint256, receiver: address) -> uint256: nonpayable
    def price_oracle() -> uint256: view
    def fee() -> uint256: view
    def coins(i: uint256) -> address: view

interface PriceOracle:
    def price() -> uint256: view
    def price_w() -> uint256: nonpayable

interface Factory:
    def agg() -> PriceOracle: view
    def fee_receiver() -> address: view

interface LT:
    def balanceOf(addr: address) -> uint256: view
    def withdraw(shares: uint256, min_assets: uint256, receiver: address) -> uint256: nonpayable
    def CRYPTOPOOL() -> CryptoPool: view
    def totalSupply() -> uint256: view

interface Erc20D:
    def decimals() -> uint8: view

interface NetPressureOracle:
    def net_pressure_and_tvl(lt: address, agg_price: uint256) -> PressureTvl: view

interface MarketRateGetter:
    def rate() -> uint256: view

interface Vault:
    def totalAssets() -> uint256: view   # crvUSD deposited in scrvUSD
    def pricePerShare() -> uint256: view
    def profitUnlockingRate() -> uint256: view   # shares released to holders per second, x 1e12
    def lastProfitUpdate() -> uint256: view      # when rewards were last added
    def fullProfitUnlockDate() -> uint256: view  # when the running release ends
    def profitMaxUnlockTime() -> uint256: view   # time over which a new reward is released

# The real FeeDistributor (contracts/dao/FeeDistributor.vy) stores the sets as a
# DynArray[..., MAX_TOKENS][N], so its only public accessor is the element getter
# token_sets(set_id, i) -> token (no whole-array getter, no length) - see _token_set.
interface FeeDistributor:
    def current_token_set() -> uint256: view
    def token_sets(set_id: uint256, i: uint256) -> address: view
    def fill_epochs(): nonpayable


event Trigger:
    pressure: uint256
    sink: uint256
    bonus_apr: uint256
    rate: uint256

event Paid:
    crvusd: uint256

event StepFailed:
    pass

event SetPressureLts:
    lts: DynArray[address, MAX_POOLS]

event SetSplitFraction:
    fraction: uint256

event SetEmaTime:
    ema_time: uint256

event SetStakedEma:
    staked_ema: uint256

event SetMaxPayTime:
    max_pay_time: uint256

event SetScrvusd:
    vault: indexed(address)
    rewards_handler: indexed(address)

event SetManager:
    manager: indexed(address)

event SetStepGas:
    step_gas: uint256

event SetSources:
    net_pressure: indexed(address)
    market_rate_getter: indexed(address)
    fee_distributor: indexed(address)

event SetGains:
    feedforward_gain: int256
    kp: int256
    ki: int256
    kd: int256
    max_integral: int256
    sink_cap: int256
    dead_band: uint256
    sink_per_offer: uint256
    d_filter_time: uint256

event SetExecutionParams:
    swap_fee_multiplier: uint256
    dust_floor: uint256

event Recover:
    token: indexed(address)
    amount: uint256


struct Signals:
    pressure: uint256   # max(0, summed net pressure) / half_tvl, 1e18
    sink: uint256       # crvUSD in scrvUSD / half_tvl, 1e18

# A cached PressureTvl plus a `cached` flag (half_tvl/net_pressure can legitimately be 0,
# so 0 doesn't mean "absent"). Used for the per-trigger transient cache below.
struct CachedPt:
    cached: bool
    net_pressure: int256
    half_tvl: uint256


PRECISION: constant(uint256) = 10**18
PRECISION_SIGNED: constant(int256) = 10**18   # 1e18 for the controller's int256 fixed-point
FEE_DENOM: constant(uint256) = 10**10   # Curve pool fee() is scaled to 1e10
SECONDS_PER_YEAR: constant(uint256) = 365 * 86400
MAX_POOLS: constant(uint256) = 20
MAX_TOKENS: constant(uint256) = 100   # must match FeeDistributor.MAX_TOKENS

# Generous magnitude ceilings on the DAO-set params. Purely a safety rail: they keep the
# controller's target/offer/integral products (gain*signal, gain*gain) well inside int256,
# so no configuration can make trigger() overflow-revert and brick the controller. Set far
# above any sane tuned value (the largest default is ki = 1988e18 << 1e24), so they never
# constrain real tuning.
MAX_PARAM: constant(uint256) = 10**24
MAX_PARAM_SIGNED: constant(int256) = 10**24
MAX_FILTER_TIME: constant(uint256) = 10**9   # ~31.7 yr ceiling on the derivative filter Tf (s)
# The step's gas budget inside fill_epochs() is capped far below a block, so no setting can
# ask for more gas than a transaction can bring (which would block the fee route).
UNLOCK_RATE_PRECISION: constant(uint256) = 10**12   # scale of the vault's profitUnlockingRate
MIN_GROWTH: constant(uint256) = 10**6   # least share-price growth (in 1e-18 crvUSD per share) a reading is taken from
MAX_STEP_GAS: constant(uint256) = 10_000_000
STEP_GAS_RESERVE: constant(uint256) = 60_000   # left to fill_epochs() after the step, for its bookkeeping

CRVUSD: public(immutable(IERC20))
FACTORY: public(immutable(Factory))   # owns the crvUSD aggregator config (Factory.agg)

# Wiring (DAO-settable)
net_pressure: public(NetPressureOracle)
market_rate_getter: public(MarketRateGetter)
fee_distributor: public(FeeDistributor)
pressure_lts: public(DynArray[address, MAX_POOLS])
vault: public(Vault)                  # scrvUSD: its deposits are the sink
rewards_handler: public(address)      # scrvUSD RewardsHandler: where the stream is paid

# Optional operator role: may set_gains(), set_execution_params(), set_max_pay_time(),
# set_staked_ema() and set_step_gas(). The DAO (owner) can do all of that too; setting
# manager to empty(address) makes those actions DAO-only.
manager: public(address)

split_fraction: public(uint256)       # 1e18, portion kept for the reserve
kept: public(HashMap[address, uint256])   # LT shares already split, waiting to be converted

# Controller params (1e18; signed where they can multiply a signed term)
feedforward_gain: public(int256)   # alpha
kp: public(int256)
ki: public(int256)
kd: public(int256)
max_integral: public(int256)       # integral clamp (>=0)
sink_cap: public(int256)           # target-sink clamp (>=0)
dead_band: public(uint256)
sink_per_offer: public(uint256)    # beta
d_filter_time: public(uint256)     # derivative low-pass filter time constant Tf (s)
swap_fee_multiplier: public(uint256)  # min_dy = oracle * (1 - mult*pool_fee)
dust_floor: public(uint256)        # skip converting LT balances below this

# State
integral: public(int256)
prev_pressure: public(uint256)
d_pressure: public(int256)         # filtered derivative of pressure (per year, 1e18)
last_ts: public(uint256)
active: public(bool)               # controller runs only while connected (see _connected)
rate: public(uint256)              # crvUSD per second, set by the last step
max_pay_time: public(uint256)      # longest time (s) one payment may cover, DAO-settable
failed_steps: public(uint256)      # steps that failed inside fill_epochs() (see StepFailed)
step_gas: public(uint256)          # gas given to the step inside fill_epochs()

# Time-weighted EMA of the crvUSD deposited in scrvUSD, read off the vault's share price.
# The vault releases its rewards to the holders by burning the shares it holds for them,
# evenly over time, which makes the share price grow - the slower, the more is deposited.
# Between two readings
#     1 / price then - 1 / price now = shares burnt in between / average deposits,
# so the average deposits of that stretch of time follow from the two prices and the
# vault's own release rate. Deposits and withdrawals do not move the share price, so a
# deposit made (or pulled) just for a reading changes nothing: only being in or out over
# time does. Each stretch enters the EMA with the time it lasted.
staked_ema: public(uint256)              # smoothed crvUSD in scrvUSD
staked_ema_ts: public(uint256)           # time of the last share-price reading
pps_last: public(uint256)                # share price at that reading
unlock_rate_last: public(uint256)        # the vault's release rate at that reading
unlock_end_last: public(uint256)         # when that release was due to end
ema_time: public(uint256)                # EMA smoothing time constant (s), DAO-settable

# cryptopool -> its asset already given an infinite approval. Each pool has exactly
# one asset (coin1), so a single flag per pool lets us approve once and then skip the
# approve extcall (and its storage write) on every later conversion.
pool_approved: public(HashMap[CryptoPool, bool])

# Per-trigger() cache of the heavy net_pressure_and_tvl call. The same pool can need it
# for both fee conversion (half_tvl -> withdraw floor) and the controller (net_pressure),
# so _convert_fees writes it here and _signals reads it -> one lp_oracle_2 solve per
# pool. transient: cleared at the end of every tx, so each trigger() starts fresh.
_npt: transient(HashMap[address, CachedPt])


@deploy
def __init__(crvusd: IERC20, factory: Factory, net_pressure: NetPressureOracle,
             market_rate_getter: MarketRateGetter, fee_distributor: FeeDistributor,
             vault: Vault, rewards_handler: address, split_fraction: uint256, owner: address):
    """
    @notice Deploy the controller with a zero rate (the DAO sets the gains).
    @param crvusd The crvUSD token: the reserve and reward asset.
    @param factory The YB Factory: the owner of the crvUSD aggregator config.
    @param net_pressure The YBNetPressure oracle (net pressure + oracle TVL).
    @param market_rate_getter Source of the market rate the offer is quoted against.
    @param fee_distributor FeeDistributor whose token set lists the LT fees to convert.
    @param vault The scrvUSD vault whose deposits are the controller's sink.
    @param rewards_handler The scrvUSD RewardsHandler that receives the crvUSD.
    @param split_fraction Fraction (1e18) of each LT balance kept for the reserve.
    @param owner DAO address that owns the configuration and reserve.
    """
    ownable.__init__()
    ownable._transfer_ownership(owner)
    assert split_fraction <= PRECISION, "fraction > 1"
    CRVUSD = crvusd
    FACTORY = factory
    self.vault = vault
    self.rewards_handler = rewards_handler
    self.net_pressure = net_pressure
    self.market_rate_getter = market_rate_getter
    self.fee_distributor = fee_distributor
    self.split_fraction = split_fraction

    # No default gains: PID.vy's are tuned for a pool sink. All gains start at zero and the
    # dead band at 1x, so the offer is 1x (no bonus, zero rate) until the DAO sets gains
    # tuned for scrvUSD.
    self.dead_band = PRECISION
    self.sink_per_offer = PRECISION
    self.d_filter_time = 6 * 3600                          # 6h derivative filter (Tf)
    self.swap_fee_multiplier = 3 * 10**18 // 2             # 1.5
    self.dust_floor = 10**12
    self.last_ts = block.timestamp
    # One week, the time scrvUSD itself takes to release a payment. DAO-tunable via set_ema_time.
    self.ema_time = 7 * 86400
    self.max_pay_time = 7 * 86400                          # 1 week
    self.step_gas = 3_000_000
    # The average starts from the deposits of this moment (the DAO can post another start,
    # see set_staked_ema); the share-price readings start with the first trigger.
    self.staked_ema = staticcall vault.totalAssets()


# --- fee conversion ----------------------------------------------------------

@internal
def _ensure_pool_approval(pool: CryptoPool, asset: IERC20):
    """
    @notice Grant `pool` an infinite allowance for its `asset` once, then remember it.
    @dev Skips the approve extcall (and its storage write) on subsequent conversions
         through the same pool, so normal operation pays only an SLOAD.
    @param pool The Curve cryptopool the asset is swapped in.
    @param asset The pool's asset (coin1) to approve.
    """
    if not self.pool_approved[pool]:
        assert extcall asset.approve(pool.address, max_value(uint256), default_return_value=True)
        self.pool_approved[pool] = True


@internal
@view
def _token_set() -> DynArray[address, MAX_TOKENS]:
    """Read the FeeDistributor's current token set. Its `token_sets` is a DynArray[][], so
    the only getter is token_sets(set_id, i) -> token (no whole-array getter, no length) -
    enumerate by index until the bounds check reverts."""
    fd: address = self.fee_distributor.address
    set_id: uint256 = staticcall self.fee_distributor.current_token_set()
    out: DynArray[address, MAX_TOKENS] = []
    for i: uint256 in range(MAX_TOKENS):
        success: bool = False
        response: Bytes[32] = b""
        success, response = raw_call(
            fd,
            abi_encode(set_id, i, method_id=method_id("token_sets(uint256,uint256)")),
            max_outsize=32, is_static_call=True, revert_on_failure=False)
        if not success:
            break  # index past the end of the DynArray -> bounds check reverted
        out.append(abi_decode(response, address))
    return out


@internal
def _convert_fees(agg_price: uint256):
    """
    @notice Convert any held LT fees into crvUSD.
    @dev For each LT in the FeeDistributor token set, withdraw its asset then swap to
         crvUSD in that LT's cryptopool. Both legs are bounded by the same
         manipulation-resistant discount (swap_fee_multiplier * pool fee): the withdraw
         by the price_oracle-fair value of the shares (half_tvl-based), the swap by the
         price_oracle. The swap is best-effort - a pool that can't meet its min_dy is
         skipped rather than reverting the whole trigger. Caches net_pressure_and_tvl in
         transient storage so the controller can reuse it without re-running the lp_oracle_2 solve.
    @param agg_price The crvUSD aggregator price (1e18), read once per trigger.
    """
    token_set: DynArray[address, MAX_TOKENS] = self._token_set()
    for lt_addr: address in token_set:
        lt: LT = LT(lt_addr)
        shares: uint256 = staticcall lt.balanceOf(self)
        if shares < self.dust_floor:
            continue
        pool: CryptoPool = staticcall lt.CRYPTOPOOL()
        asset: IERC20 = IERC20(staticcall pool.coins(1))
        p_o: uint256 = staticcall pool.price_oracle()
        # pool.fee() is scaled to FEE_DENOM (1e10); discount is rescaled to 1e18 and
        # capped at PRECISION so a large multiplier/fee floors the min at 0, not underflow.
        discount: uint256 = min(self.swap_fee_multiplier * (staticcall pool.fee()) // FEE_DENOM, PRECISION)

        # Heavy oracle call (the lp_oracle_2 solve), cached for the controller pass.
        pt: PressureTvl = staticcall self.net_pressure.net_pressure_and_tvl(lt_addr, agg_price)
        self._npt[lt_addr] = CachedPt(cached=True, net_pressure=pt.net_pressure, half_tvl=pt.half_tvl)

        # 1) Withdraw, bounded by the price_oracle-fair value of the shares:
        #    half_tvl * shares/totalSupply / price_oracle, in the asset's own decimals.
        #    Reuses pt.half_tvl from the cached solve above, so no second oracle call.
        precision1: uint256 = 10 ** (18 - convert(staticcall Erc20D(asset.address).decimals(), uint256))
        fair_assets: uint256 = pt.half_tvl * shares // (staticcall lt.totalSupply()) * PRECISION // p_o // precision1
        min_assets: uint256 = fair_assets * (PRECISION - discount) // PRECISION
        asset_out: uint256 = extcall lt.withdraw(shares, min_assets, self)
        self.kept[lt_addr] = 0   # every share held was withdrawn: none is waiting any more
        if asset_out == 0:
            continue
        # Sell all that is held of the asset, so that what an earlier failed swap left here
        # is retried, not left for the DAO to sweep.
        asset_out = staticcall asset.balanceOf(self)
        # 2) Swap asset -> crvUSD, bounded by the EMA price minus the same discount. Best-effort:
        #    a pool that can't meet min_dy (EMA gap wider than the discount) is skipped instead of
        #    reverting the trigger, so one stuck pool can't block the rest. The withdrawn asset then
        #    stays in the reserve (recoverable) until it can be converted.
        min_dy: uint256 = asset_out * precision1 * p_o // PRECISION * (PRECISION - discount) // PRECISION
        self._ensure_pool_approval(pool, asset)
        swapped: bool = raw_call(
            pool.address,
            abi_encode(convert(1, uint256), convert(0, uint256), asset_out, min_dy, self,
                       method_id=method_id("exchange(uint256,uint256,uint256,uint256,address)")),
            max_outsize=0, revert_on_failure=False)  # coin1 (asset) -> coin0 (crvUSD)


# --- scrvUSD-deposit EMA (time-weighted, read off the share price) -----------

@internal
@pure
def _released(rate: uint256, start: uint256, stop: uint256, end: uint256) -> uint256:
    """Shares (x 1e12) that a release running at `rate` until `end` lets go between
    `start` and `stop` (stop >= start)."""
    return rate * (min(stop, end) - min(start, end))


@internal
@view
def _released_across(v: Vault, rate: uint256, end: uint256, updated: uint256, all_along: uint256) -> uint256:
    """
    @notice Shares (x 1e12) released since the last reading if rewards were added in between,
            the last time at `updated`; 0 if that cannot be told.
    @dev The vault merges a new reward into the running release: the time left becomes the
         average of the old time left and the full unlock time, weighted with the shares. So
         (shares locked) x (unlock time - time left), the "age" of what is locked, does not
         change when a reward is added and grows only as shares are released. Its value
         right after the last addition therefore gives a CEILING on what was released before
         it, whatever was added when in between:
             locked x age right after the last addition
               / time the release known from the last reading had left at that addition
             - rate x age of that release at the last reading
         With one addition this is the exact amount. With more it can be far too high, so
         the smaller of it and the plain guess is taken, the guess being the larger of the
         two ways the release can have run (the present rate all along, or the old rate up
         to the last addition). Cannot be told: if the release known from the last reading
         ran out before the last addition (another one may have run, and ended, unseen in
         between), or if the vault's unlock time does not fit its releases (it was changed).
    @param all_along Shares (x 1e12) released if the present release ran all along.
    """
    t0: uint256 = self.staked_ema_ts
    rate0: uint256 = self.unlock_rate_last
    end0: uint256 = self.unlock_end_last
    unlock_time: uint256 = staticcall v.profitMaxUnlockTime()
    left: uint256 = unlock_time                  # nothing was being released: like a fresh, empty release
    if end0 > t0:
        left = end0 - t0
    period: uint256 = end - updated              # time the present release had left at the last addition
    gap: uint256 = updated - t0
    if left > unlock_time or period > unlock_time or gap >= left:
        return 0
    after: uint256 = self._released(rate, updated, block.timestamp, end)
    ceiling: uint256 = rate * period * (unlock_time - period) // (left - gap)
    ceiling -= min(ceiling, rate0 * (unlock_time - left))
    return min(max(all_along, self._released(rate0, t0, updated, end0) + after), ceiling + after)


@internal
def _checkpoint_tvl():
    """
    @notice Read the average scrvUSD deposits since the last reading off the share price,
            fold them into the EMA, and note the present state for the next reading.
    @dev average deposits = shares released since the last reading
                                 / (1 / price then - 1 / price now)
         (their time-weighted harmonic mean). If rewards were added in between, the release
         changed at a moment this contract did not see: see _released_across(). Nothing is
         read, and the EMA left as it is,
         - without enough price growth (nothing being released),
         - while the vault shows no release at all (end == 0: it was reset, and what ran
           before the reset cannot be told), and
         - where _released_across() cannot tell what was released.
    """
    v: Vault = self.vault
    pps: uint256 = staticcall v.pricePerShare()
    rate: uint256 = staticcall v.profitUnlockingRate()
    end: uint256 = staticcall v.fullProfitUnlockDate()
    t0: uint256 = self.staked_ema_ts
    pps0: uint256 = self.pps_last
    if block.timestamp > t0 and pps0 > 0 and pps >= pps0 + MIN_GROWTH and end > 0:
        released: uint256 = self._released(rate, t0, block.timestamp, end)
        updated: uint256 = staticcall v.lastProfitUpdate()
        if updated > t0:
            released = self._released_across(v, rate, end, updated, released)
        if released > 0:
            staked: uint256 = released * pps0 // (pps - pps0) * pps // (UNLOCK_RATE_PRECISION * PRECISION)
            dt: uint256 = block.timestamp - t0
            alpha: uint256 = convert(math._wad_exp(-convert(dt * PRECISION // self.ema_time, int256)), uint256)
            self.staked_ema = (staked * (PRECISION - alpha) + self.staked_ema * alpha) // PRECISION
    self.staked_ema_ts = block.timestamp
    self.pps_last = pps
    self.unlock_rate_last = rate
    self.unlock_end_last = end


@external
@view
def tvl_ema() -> uint256:
    """
    @notice Time-weighted EMA of the crvUSD deposited in scrvUSD, as of the last reading.
    @return Smoothed crvUSD in scrvUSD.
    """
    return self.staked_ema


# --- controller --------------------------------------------------------------

@internal
@view
def _signals(agg_price: uint256) -> Signals:
    """
    @notice Compute the controller's manipulation-resistant inputs.
    @dev Reads each pool's net_pressure_and_tvl from the per-trigger transient cache
         (populated by _convert_fees) when present, else fetches it. So a pool in both
         the fee set and pressure_lts pays the lp_oracle_2 solve once per trigger().
    @param agg_price The crvUSD aggregator price (1e18), read once per trigger.
    @return Signals(pressure, sink), the relative (per half-TVL) controller inputs.
    """
    s: Signals = empty(Signals)
    half_tvl: uint256 = 0   # normalizer (sum of each AMM's half-TVL); not needed beyond this
    net: int256 = 0
    for lt: address in self.pressure_lts:
        c: CachedPt = self._npt[lt]
        pt: PressureTvl = empty(PressureTvl)
        if c.cached:
            pt = PressureTvl(net_pressure=c.net_pressure, half_tvl=c.half_tvl)
        else:
            pt = staticcall self.net_pressure.net_pressure_and_tvl(lt, agg_price)
        half_tvl += pt.half_tvl   # already the AMM equity (half-TVL); non-manipulable
        net += pt.net_pressure
    assert half_tvl > 0, "No pools"
    if net > 0:
        s.pressure = convert(net, uint256) * PRECISION // half_tvl
    # Sink = the crvUSD deposited in scrvUSD, as its time-weighted average - never the value
    # of this instant, which a deposit made (or pulled) just for this step could set at will.
    sink_abs: uint256 = self.staked_ema
    s.sink = sink_abs * PRECISION // half_tvl
    return s


@internal
@view
def _connected() -> bool:
    """True iff the DAO has installed this controller as the fee_distributor of the Factory
    fee_receiver - i.e. the live fee route is a FeeSplitter whose fee_distributor() points
    back at this contract. The controller runs only while connected, so it never integrates
    over the (multi-day) pre-connection window. Self-verifying: no stored splitter address,
    and only the DAO (admin-gated) can install a fee_receiver, so it cannot be spoofed."""
    fr: address = staticcall FACTORY.fee_receiver()
    if fr == empty(address):
        return False
    # fr may be a plain FeeDistributor with no fee_distributor() - safe-call, treat a miss as not-connected.
    success: bool = False
    response: Bytes[32] = b""
    success, response = raw_call(fr, method_id("fee_distributor()"), max_outsize=32,
                                 is_static_call=True, revert_on_failure=False)
    return success and len(response) == 32 and abi_decode(response, address) == self


@internal
def _pay(rate_now: uint256):
    """
    @notice Pay what the stream accrued since the last step into scrvUSD.
    @dev The elapsed time is paid at the smaller of the rate set when it began and the
         rate found now (rate_now): a rate set in a spike of pressure that is gone by the
         next step, or a trigger timed at a peak, pays nothing extra. Capped to the
         reserve: if the reserve runs dry the effective rate simply drops to zero with no
         reverts. The elapsed time counts up to max_pay_time only, so a rate nobody
         refreshed stops paying. Must run before last_ts and rate are updated.
    @param rate_now The rate this step is about to set.
    """
    elapsed: uint256 = min(block.timestamp - self.last_ts, self.max_pay_time)
    amount: uint256 = min(min(self.rate, rate_now) * elapsed, staticcall CRVUSD.balanceOf(self))
    if amount > 0:
        handler: address = self.rewards_handler
        assert extcall CRVUSD.transfer(handler, amount, default_return_value=True)
        # Best-effort, so the scrvUSD side can't block the FeeDistributor.
        processed: bool = raw_call(handler, method_id("process_rewards()"),
                                   max_outsize=0, revert_on_failure=False)
        # The payment changes the vault's release: the next reading starts from the new one.
        v: Vault = self.vault
        self.unlock_rate_last = staticcall v.profitUnlockingRate()
        self.unlock_end_last = staticcall v.fullProfitUnlockDate()
        log Paid(crvusd=amount)


@internal
def _trigger():
    """
    @dev A no-op that only keeps the clock fresh until the DAO installs this controller as
         the fee_distributor of the Factory fee_receiver (see _connected). The controller
         then starts from a clean slate, so it never winds the integral or kicks the
         derivative over the multi-day pre-connection window.
    """
    self._checkpoint_tvl()
    if not self._connected():
        if self.active:                          # active -> inactive edge: stop the stream
            self.active = False
            self._pay(self.rate)                 # unwired by the DAO: what accrued until now is paid
            self.rate = 0
        self.last_ts = block.timestamp           # keep the clock fresh; integrate nothing
        return

    # One crvUSD aggregator read (it is heavy) shared by the whole trigger: every market's
    # PressureTvl uses the same agg_price. price_w checkpoints the aggregator's EMA too.
    agg_price: uint256 = extcall (staticcall FACTORY.agg()).price_w()
    self._convert_fees(agg_price)
    s: Signals = self._signals(agg_price)

    if not self.active:
        # Just connected: restart from now with a clean slate (dt == 0 and dp == 0 this step,
        # integral/derivative zeroed) so the dormant gap neither integrates nor kicks.
        self.active = True
        self.last_ts = block.timestamp
        self.prev_pressure = s.pressure
        self.integral = 0
        self.d_pressure = 0

    # The controller steps on EVERY connected call (no min-interval throttle). A same-block
    # re-trigger has dt == 0, which is safe: the integral is dt-weighted (adds 0) and the
    # derivative denominator (Tf + dt) stays positive because d_filter_time (Tf) > 0.

    dt_years: int256 = convert((block.timestamp - self.last_ts) * PRECISION // SECONDS_PER_YEAR, int256)
    error: int256 = convert(s.pressure, int256) - convert(s.sink, int256)

    integral: int256 = self.integral + error * dt_years // PRECISION_SIGNED
    integral = max(0, min(integral, self.max_integral))
    self.integral = integral

    # Filtered ("dirty") derivative. The raw Δpressure/dt spikes on a one-block step,
    # diverges as dt->0, and - because deposits are stepwise - is mostly zeros with the
    # occasional spike. Smooth it with a first-order filter instead (Åström discrete form,
    # dt & Tf in years):  d[k] = (Tf*d[k-1] + Δpressure) / (Tf + dt). This converges to the
    # true slope on a steady ramp, turns a step into a bounded pulse (~Δ/Tf) that decays
    # over Tf, and stays finite even when dt == 0 (a same-block re-trigger): Tf > 0 is
    # enforced, so the denominator (Tf + dt) never vanishes. Stored signed so it decays
    # correctly; only its rising part feeds the target (the D term adds urgency on rising
    # pressure, it does not subtract on falling).
    tf_years: int256 = convert(self.d_filter_time * PRECISION // SECONDS_PER_YEAR, int256)
    dp: int256 = convert(s.pressure, int256) - convert(self.prev_pressure, int256)
    d_pressure: int256 = (tf_years * self.d_pressure // PRECISION_SIGNED + dp) * PRECISION_SIGNED // (tf_years + dt_years)
    self.d_pressure = d_pressure
    self.prev_pressure = s.pressure

    target: int256 = (self.feedforward_gain * convert(s.pressure, int256) // PRECISION_SIGNED
                      + self.kp * error // PRECISION_SIGNED
                      + self.ki * integral // PRECISION_SIGNED
                      + self.kd * max(0, d_pressure) // PRECISION_SIGNED)
    # Clamp only the TOP (sink_cap); target stays signed. When no sink is wanted it goes
    # negative, so the offer below can fall back to 1x (no bonus) and the sink drains -
    # instead of being pinned at the dead band, paying a perpetual (dead_band-1)*market.
    target = min(target, self.sink_cap)

    # Offered APR multiple, built signed and floored at 1x (PRECISION). bonus_apr is then
    # zero exactly when the controller wants no sink (offer clamped to 1x).
    offer_signed: int256 = (convert(self.dead_band, int256)
                            + target * PRECISION_SIGNED // convert(self.sink_per_offer, int256))
    offer_multiple: uint256 = convert(max(offer_signed, PRECISION_SIGNED), uint256)
    market_rate: uint256 = staticcall self.market_rate_getter.rate()
    bonus_apr: uint256 = 0
    if offer_multiple > PRECISION:
        bonus_apr = (offer_multiple - PRECISION) * market_rate // PRECISION

    # crvUSD/sec so scrvUSD holders earn ~bonus_apr on the crvUSD deposited there. Uses the
    # SMALLER of the average and the live value - the raw deposits here would let a flash
    # deposit pump the rate, draining the reserve; deposits pulled for the step lower it.
    staked_value: uint256 = min(self.staked_ema, staticcall self.vault.totalAssets())
    rate: uint256 = bonus_apr * staked_value // PRECISION // SECONDS_PER_YEAR

    self._pay(rate)                              # the elapsed time: at the smaller of the old rate and this one
    self.rate = rate
    self.last_ts = block.timestamp
    log Trigger(pressure=s.pressure, sink=s.sink, bonus_apr=bonus_apr, rate=rate)


@external
@nonreentrant
def trigger():
    """
    @notice Convert fees, pay scrvUSD what the stream accrued and update the rate.
            Permissionless. Reverts if the step cannot run (fill_epochs() does not).
    @dev Fee shares that reached this contract outside the FeeSplitter are shared with the
         FeeDistributor first, as in fill_epochs(), so nothing is converted unshared.
    """
    self._forward()
    self._trigger()


@external
def trigger_self():
    """
    @notice The same step as trigger(), callable by this contract only.
    @dev fill_epochs() runs the step through this call so that a failing step (an oracle
         that reverts, a market that cannot be withdrawn from) is caught there and cannot
         block the fee route. Not @nonreentrant: fill_epochs() holds the lock meanwhile.
    """
    assert msg.sender == self, "Not self"
    self._trigger()


@external
@view
def preview_signals() -> Signals:
    """
    @notice The controller's current inputs, for monitoring/tuning.
    @return Signals(pressure, sink), the relative (per half-TVL) controller inputs.
    """
    return self._signals(staticcall (staticcall FACTORY.agg()).price())


# --- read-only surface for the FeeSplitter -----------------------------------

@external
@view
def current_token_set() -> uint256:
    """The FeeDistributor's current token set id, passed through for the FeeSplitter."""
    return staticcall self.fee_distributor.current_token_set()


@external
@view
def token_sets(set_id: uint256, i: uint256) -> address:
    """Element `i` of the FeeDistributor's token set, passed through (reverts past the end)."""
    return staticcall self.fee_distributor.token_sets(set_id, i)


# --- forwarding --------------------------------------------------------------

@internal
def _forward() -> FeeDistributor:
    """
    @notice Forward the FeeDistributor's share of the LT fees that arrived here and keep
            the rest for the reserve.
    @dev The share is taken once per arriving fee: what was kept before and is still
         waiting to be converted (self.kept) is not split again.
    @return The FeeDistributor the share went to.
    """
    fd: FeeDistributor = self.fee_distributor
    token_set: DynArray[address, MAX_TOKENS] = self._token_set()
    fraction: uint256 = self.split_fraction

    for lt_addr: address in token_set:
        lt: IERC20 = IERC20(lt_addr)
        bal: uint256 = staticcall lt.balanceOf(self)
        arrived: uint256 = bal - min(self.kept[lt_addr], bal)
        if arrived == 0:
            continue
        rest: uint256 = arrived - arrived * fraction // PRECISION
        if rest > 0:
            assert extcall lt.transfer(fd.address, rest, default_return_value=True)
        self.kept[lt_addr] = bal - rest
    return fd


@external
@nonreentrant
def fill_epochs():
    """
    @notice Forward the FeeDistributor's share of the LT fees that arrived here and poke
            it, keep the rest for the reserve, then run the controller.
            Permissionless; the FeeSplitter calls it after forwarding the non-PID share.
    @dev The controller's step comes last and is best-effort, so it cannot block the
         FeeDistributor. It runs on a fixed gas budget (step_gas) that must be there in
         full: with less, the whole call reverts, so neither a caller nor a gas estimate
         (which looks for the least gas that does not revert) can make the step fail by
         sending too little.
    """
    fd: FeeDistributor = self._forward()
    extcall fd.fill_epochs()

    step_gas: uint256 = self.step_gas
    assert msg.gas >= step_gas * 64 // 63 + STEP_GAS_RESERVE, "More gas"
    if not raw_call(self, method_id("trigger_self()"), max_outsize=0, gas=step_gas, revert_on_failure=False):
        self.failed_steps += 1
        log StepFailed()


# --- DAO / manager control ---------------------------------------------------

@internal
@view
def _check_owner_or_manager():
    """Allow the DAO (owner) or the manager role. A zero manager is DAO-only, since
    msg.sender can never be empty(address)."""
    assert msg.sender == ownable.owner or msg.sender == self.manager, "Not manager"


@external
def set_manager(manager: address):
    """
    @notice Set (or clear) the manager role. DAO (owner) only.
    @dev The manager may set_gains(), set_execution_params(), set_max_pay_time(),
         set_staked_ema() and set_step_gas(). Set to empty(address) to disable the role,
         making those actions DAO-only.
    @param manager The new manager, or empty(address) to disable the role.
    """
    ownable._check_owner()
    self.manager = manager
    log SetManager(manager=manager)


@external
def recover(token: IERC20, amount: uint256, to: address):
    """
    @notice Sweep the crvUSD reserve (or any token) out, e.g. by DAO vote.
    @param token Token to sweep.
    @param amount Amount to transfer.
    @param to Recipient.
    """
    ownable._check_owner()
    assert extcall token.transfer(to, amount, default_return_value=True)
    # Fee shares that were waiting here and are swept wait no longer. Left as it was, the
    # record would make fill_epochs() take the next arrival for them and not share it.
    kept: uint256 = self.kept[token.address]
    if kept > 0:
        self.kept[token.address] = min(kept, staticcall token.balanceOf(self))
    log Recover(token=token.address, amount=amount)


@external
def set_pressure_lts(lts: DynArray[address, MAX_POOLS]):
    """
    @notice Set the LT markets whose net pressure is summed by the controller.
    @dev DAO only.
    @param lts The LT (market) addresses to aggregate net pressure over.
    """
    ownable._check_owner()
    self.pressure_lts = lts
    log SetPressureLts(lts=lts)


@external
def set_split_fraction(fraction: uint256):
    """
    @notice Set the fraction (1e18) of incoming LT fees kept for the reserve.
    @dev DAO only. Must be <= 1e18.
    @param fraction New split fraction, 1e18 == 100%.
    """
    ownable._check_owner()
    assert fraction <= PRECISION, "fraction > 1"
    self.split_fraction = fraction
    log SetSplitFraction(fraction=fraction)


@external
def set_ema_time(ema_time: uint256):
    """
    @notice Set the scrvUSD-deposit EMA smoothing time constant (seconds). DAO only.
    @dev Settles the EMA at the old constant first. Larger == smoother, and a holder has to
         stay away for longer to move it, but slower to track genuine sink changes.
    @param ema_time New smoothing time constant in seconds (> 0).
    """
    ownable._check_owner()
    assert ema_time > 0, "ema_time"
    self._checkpoint_tvl()
    self.ema_time = ema_time
    log SetEmaTime(ema_time=ema_time)


@external
def set_staked_ema(staked_ema: uint256):
    """
    @notice Set the scrvUSD-deposit EMA to a given value, starting it afresh from there.
    @dev DAO (owner) or manager. For the vote that wires the controller in, and to correct
         the average by hand; the integral gathered against the old average is dropped
         with it. The share-price readings restart from now.
    @param staked_ema The crvUSD deposited in scrvUSD to start the average from.
    """
    self._check_owner_or_manager()
    self._checkpoint_tvl()
    self.staked_ema = staked_ema
    self.integral = 0
    log SetStakedEma(staked_ema=staked_ema)


@external
def set_max_pay_time(max_pay_time: uint256):
    """
    @notice Set the longest time (seconds) one payment may cover.
    @dev DAO (owner) or manager. 0 stops all payments.
    @param max_pay_time New limit in seconds.
    """
    self._check_owner_or_manager()
    self.max_pay_time = max_pay_time
    log SetMaxPayTime(max_pay_time=max_pay_time)


@external
def set_step_gas(step_gas: uint256):
    """
    @notice Set the gas the controller's step gets inside fill_epochs().
    @dev DAO (owner) or manager. Must be <= MAX_STEP_GAS. Too little and the step fails
         there every time (it still runs through trigger()); the fee route is not affected.
    @param step_gas New gas budget.
    """
    self._check_owner_or_manager()
    assert step_gas <= MAX_STEP_GAS, "step_gas"
    self.step_gas = step_gas
    log SetStepGas(step_gas=step_gas)


@external
def set_scrvusd(vault: Vault, rewards_handler: address):
    """
    @notice Set the scrvUSD vault whose deposits are the sink and the RewardsHandler the
            stream is paid to.
    @dev DAO only. The share-price readings restart on the new vault; the EMA itself is
         not touched: call set_staked_ema() when the vault changes.
    @param vault The scrvUSD vault.
    @param rewards_handler The scrvUSD RewardsHandler.
    """
    ownable._check_owner()
    self.vault = vault
    self.rewards_handler = rewards_handler
    self.pps_last = 0                            # a reading across two vaults would mean nothing
    self._checkpoint_tvl()
    log SetScrvusd(vault=vault.address, rewards_handler=rewards_handler)


@external
def set_sources(net_pressure: NetPressureOracle, market_rate_getter: MarketRateGetter,
                fee_distributor: FeeDistributor):
    """
    @notice Set the controller's data sources.
    @dev DAO only.
    @param net_pressure The YBNetPressure oracle (net pressure + oracle TVL).
    @param market_rate_getter Source of the market rate the offer is quoted against.
    @param fee_distributor FeeDistributor whose token set lists the LT fees to convert.
    """
    ownable._check_owner()
    self.net_pressure = net_pressure
    self.market_rate_getter = market_rate_getter
    self.fee_distributor = fee_distributor
    log SetSources(net_pressure=net_pressure.address, market_rate_getter=market_rate_getter.address,
                   fee_distributor=fee_distributor.address)


@external
def set_gains(feedforward_gain: int256, kp: int256, ki: int256, kd: int256,
              max_integral: int256, sink_cap: int256, dead_band: uint256, sink_per_offer: uint256,
              d_filter_time: uint256):
    """
    @notice Set the controller gains and clamps (all 1e18-scaled except d_filter_time).
    @dev DAO (owner) or manager. Every param is magnitude-bounded (|signed| <= MAX_PARAM_SIGNED, unsigned
         <= MAX_PARAM, d_filter_time in (0, MAX_FILTER_TIME]) so the controller math cannot
         overflow int256. Also requires max_integral >= 0, sink_cap >= 0, sink_per_offer > 0,
         d_filter_time > 0.
    @param feedforward_gain Proportional gain on the raw pressure.
    @param kp Proportional gain on the coverage error (pressure - sink).
    @param ki Integral gain on the coverage error.
    @param kd Derivative gain on rising pressure.
    @param max_integral Clamp on the integral accumulator (anti-windup).
    @param sink_cap Clamp on the target sink.
    @param dead_band Offered APR multiple at zero target sink.
    @param sink_per_offer Target sink drawn per unit of offer above the dead band.
    @param d_filter_time Derivative low-pass filter time constant Tf (seconds); must be > 0
           (it is the derivative denominator floor, so a same-block dt==0 step stays finite).
    """
    self._check_owner_or_manager()
    assert abs(feedforward_gain) <= MAX_PARAM_SIGNED and abs(kp) <= MAX_PARAM_SIGNED
    assert abs(ki) <= MAX_PARAM_SIGNED and abs(kd) <= MAX_PARAM_SIGNED
    assert max_integral >= 0 and max_integral <= MAX_PARAM_SIGNED
    assert sink_cap >= 0 and sink_cap <= MAX_PARAM_SIGNED
    assert dead_band <= MAX_PARAM
    assert sink_per_offer > 0 and sink_per_offer <= MAX_PARAM
    assert d_filter_time > 0 and d_filter_time <= MAX_FILTER_TIME
    self.feedforward_gain = feedforward_gain
    self.kp = kp
    self.ki = ki
    self.kd = kd
    self.max_integral = max_integral
    self.sink_cap = sink_cap
    self.dead_band = dead_band
    self.sink_per_offer = sink_per_offer
    self.d_filter_time = d_filter_time
    log SetGains(feedforward_gain=feedforward_gain, kp=kp, ki=ki, kd=kd, max_integral=max_integral,
                 sink_cap=sink_cap, dead_band=dead_band, sink_per_offer=sink_per_offer,
                 d_filter_time=d_filter_time)


@external
def set_execution_params(swap_fee_multiplier: uint256, dust_floor: uint256):
    """
    @notice Set fee-conversion parameters.
    @dev DAO (owner) or manager.
    @param swap_fee_multiplier Slippage multiplier (1e18); min_dy = oracle*(1 -
           multiplier*pool_fee). Bounded by MAX_PARAM so swap_fee_multiplier*pool.fee()
           cannot overflow before the discount is capped at PRECISION.
    @param dust_floor LT balance below which fee conversion is skipped.
    """
    self._check_owner_or_manager()
    assert swap_fee_multiplier <= MAX_PARAM
    self.swap_fee_multiplier = swap_fee_multiplier
    self.dust_floor = dust_floor
    log SetExecutionParams(swap_fee_multiplier=swap_fee_multiplier, dust_floor=dust_floor)
