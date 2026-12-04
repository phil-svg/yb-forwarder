"""Shared fixtures for the ScrvUSDController suite.

Compile-once deployers for the real contracts (ScrvUSDController, and the FeeSplitter as it is
deployed) and the small inline mocks they are tested against. The mocks marked "Yield Basis"
are copied unchanged from yb-core tests/net_pressure/conftest.py; the others stand in for the
parts the controller adds (scrvUSD vault, its RewardsHandler) and for one LT market with its
cryptopool, so the fee conversion can run without the whole YB market stack.
"""
from pathlib import Path

import boa
import pytest


HERE = Path(__file__).resolve().parent
CONTROLLER = str(HERE.parent / "ScrvUSDController.vy")
FEESPLITTER = str(HERE / "yb" / "FeeSplitter.vy")    # Yield Basis: the deployed, verified source
ERC20 = str(HERE / "mocks" / "ERC20Mock.vy")         # yb-core contracts/testing


# --- mock contract sources: Yield Basis (unchanged) --------------------------

# Mirrors the real FeeDistributor (contracts/dao/FeeDistributor.vy): token_sets is a
# DynArray[IERC20, MAX_TOKENS][N], so its only accessor is the element getter
# token_sets(set_id, i) -> token (2 args) - which is exactly what FeeSplitter/PID enumerate.
FD_MOCK = """
# pragma version 0.4.3
from ethereum.ercs import IERC20
MAX_TOKENS: constant(uint256) = 100
token_sets: public(DynArray[IERC20, MAX_TOKENS][16])
current_token_set: public(uint256)
filled: public(uint256)
@deploy
def __init__():
    self.current_token_set = 1
@external
def set_tokens(t: DynArray[IERC20, MAX_TOKENS]):
    self.token_sets[1] = t
@external
def fill_epochs():
    self.filled += 1
"""

PID_MOCK = """
# pragma version 0.4.3
triggered: public(uint256)
@external
def trigger():
    self.triggered += 1
"""

NP_MOCK = """
# pragma version 0.4.3
struct PressureTvl:
    net_pressure: int256
    half_tvl: uint256
net: public(int256)
htvl: public(uint256)
@deploy
def __init__(n: int256, t: uint256):
    self.net = n
    self.htvl = t
@external
def set(n: int256, t: uint256):
    self.net = n
    self.htvl = t
@external
@view
def net_pressure_and_tvl(lt: address, agg_price: uint256) -> PressureTvl:
    return PressureTvl(net_pressure=self.net, half_tvl=self.htvl)
"""

AGG_MOCK = """
# pragma version 0.4.3
p: public(uint256)
@deploy
def __init__():
    self.p = 10**18
@external
@view
def price() -> uint256:
    return self.p
@external
def price_w() -> uint256:
    return self.p
"""

FACTORY_MOCK = """
# pragma version 0.4.3
agg: public(address)
fee_receiver: public(address)
@deploy
def __init__(a: address):
    self.agg = a
@external
def set_fee_receiver(fr: address):
    self.fee_receiver = fr
"""

MR_MOCK = """
# pragma version 0.4.3
r: public(uint256)
@deploy
def __init__(x: uint256):
    self.r = x
@external
@view
def rate() -> uint256:
    return self.r
"""


# --- mock contract sources: written for this suite ---------------------------

# Stands in for the FeeSplitter in ScrvUSDController._connected(): the controller runs only
# when the Factory's fee_receiver is a contract whose fee_distributor() points back at it.
SPLITTER_MOCK = """
# pragma version 0.4.3
fee_distributor: public(address)
@deploy
def __init__(fd: address):
    self.fee_distributor = fd
"""

# The scrvUSD vault as the controller sees it, with the way Yearn V3 releases rewards: a reward
# is locked as shares the vault itself holds, and these are burnt evenly over a week (several
# running releases are merged into one, as in VaultV3.process_report), which makes the share
# price grow. set() deposits or withdraws at the present share price - the test knob for the
# sink; reward() adds a reward. crvUSD paid in by the controller only enters this accounting
# after follow(token): by default it simply accumulates on the mock's token balance.
VAULT_MOCK = """
# pragma version 0.4.3
from ethereum.ercs import IERC20
assets: public(uint256)
shares: uint256                          # all shares as stored, the locked ones included
locked: uint256                          # locked shares as stored (at the last reward)
profitUnlockingRate: public(uint256)     # shares released per second, x 1e12
lastProfitUpdate: public(uint256)
fullProfitUnlockDate: public(uint256)
reports: public(uint256)
token: IERC20
seen: uint256
WEEK: constant(uint256) = 7 * 86400
@deploy
def __init__(t: uint256):
    self.assets = t
    self.shares = t
@internal
@view
def _unlocked() -> uint256:
    if self.fullProfitUnlockDate > block.timestamp:
        return self.profitUnlockingRate * (block.timestamp - self.lastProfitUpdate) // 10**12
    elif self.fullProfitUnlockDate != 0:
        return self.locked
    return 0
@internal
@view
def _supply() -> uint256:
    return self.shares - self._unlocked()
@external
@view
def totalSupply() -> uint256:
    return self._supply()
@external
@view
def totalAssets() -> uint256:
    return self.assets
@external
@view
def profitMaxUnlockTime() -> uint256:
    return WEEK
@external
@view
def pricePerShare() -> uint256:
    supply: uint256 = self._supply()
    if supply == 0:
        return 10**18
    return 10**18 * self.assets // supply
@external
def set(t: uint256):
    supply: uint256 = self._supply()
    if t >= self.assets:                 # deposit: shares rounded down
        if supply == 0:
            self.shares += t - self.assets
        else:
            self.shares += (t - self.assets) * supply // self.assets
        self.assets = t
    elif supply > 0:                     # withdrawal: shares rounded up; the locked ones stay, with what backs them
        burn: uint256 = ((self.assets - t) * supply + self.assets - 1) // self.assets
        holders: uint256 = supply - (self.locked - self._unlocked())
        if burn >= holders:
            self.assets -= holders * self.assets // supply
            self.shares -= holders
        else:
            self.assets = t
            self.shares -= burn
@internal
def _reward(amount: uint256):
    unlocked: uint256 = self._unlocked()
    self.shares -= unlocked
    self.locked -= unlocked
    to_lock: uint256 = amount
    if self.shares > 0 and self.assets > 0:
        to_lock = amount * self.shares // self.assets
    self.assets += amount
    self.shares += to_lock
    previously_locked_time: uint256 = 0
    if self.fullProfitUnlockDate > block.timestamp:
        previously_locked_time = self.locked * (self.fullProfitUnlockDate - block.timestamp)
    self.locked += to_lock
    if self.locked > 0:
        period: uint256 = (previously_locked_time + to_lock * WEEK) // self.locked
        self.profitUnlockingRate = self.locked * 10**12 // period
        self.fullProfitUnlockDate = block.timestamp + period
        self.lastProfitUpdate = block.timestamp
    else:
        self.fullProfitUnlockDate = 0
@external
def reward(amount: uint256):
    self._reward(amount)
@external
def follow(token: IERC20):
    self.token = token
    self.seen = staticcall token.balanceOf(self)
@external
def process_report(strategy: address):
    self.reports += 1
    if self.token.address != empty(address):
        bal: uint256 = staticcall self.token.balanceOf(self)
        self._reward(bal - self.seen)
        self.seen = bal
"""

# The scrvUSD RewardsHandler: process_rewards() moves all crvUSD it holds into the vault and
# starts the release there. `broken` makes it revert, to show the controller is not blocked.
HANDLER_MOCK = """
# pragma version 0.4.3
from ethereum.ercs import IERC20
interface Vault:
    def process_report(strategy: address): nonpayable
stablecoin: public(IERC20)
vault: public(address)
broken: public(bool)
calls: public(uint256)
@deploy
def __init__(s: IERC20, v: address):
    self.stablecoin = s
    self.vault = v
@external
def set_broken(b: bool):
    self.broken = b
@external
def process_rewards():
    assert not self.broken, "broken"
    self.calls += 1
    bal: uint256 = staticcall self.stablecoin.balanceOf(self)
    assert extcall self.stablecoin.transfer(self.vault, bal, default_return_value=True)
    extcall Vault(self.vault).process_report(self.vault)
"""

# One LT fee-share token: withdraw() burns shares and pays out its asset at a fixed
# assets-per-share, refusing to go under min_assets (which it records).
LT_MOCK = """
# pragma version 0.4.3
from ethereum.ercs import IERC20
balanceOf: public(HashMap[address, uint256])
totalSupply: public(uint256)
CRYPTOPOOL: public(address)
asset: public(IERC20)
assets_per_share: public(uint256)
last_min_assets: public(uint256)
withdrawals: public(uint256)
@deploy
def __init__(pool: address, a: IERC20, aps: uint256):
    self.CRYPTOPOOL = pool
    self.asset = a
    self.assets_per_share = aps
@external
def _mint_for_testing(to: address, v: uint256):
    self.balanceOf[to] += v
    self.totalSupply += v
@external
def transfer(to: address, v: uint256) -> bool:
    self.balanceOf[msg.sender] -= v
    self.balanceOf[to] += v
    return True
@external
def withdraw(shares: uint256, min_assets: uint256, receiver: address) -> uint256:
    self.balanceOf[msg.sender] -= shares
    self.totalSupply -= shares
    out: uint256 = shares * self.assets_per_share // 10**18
    self.last_min_assets = min_assets
    self.withdrawals += 1
    assert out >= min_assets, "slippage"
    assert extcall self.asset.transfer(receiver, out, default_return_value=True)
    return out
"""

# That LT's cryptopool: coin0 = crvUSD, coin1 = the asset. exchange(1, 0, ...) sells the asset
# at a fixed execution price, refusing to go under min_dy (which it records); `broken` makes
# the swap revert.
POOL_MOCK = """
# pragma version 0.4.3
from ethereum.ercs import IERC20
coins: public(address[2])
price_oracle: public(uint256)
fee: public(uint256)
exec_price: public(uint256)
dec_mult: public(uint256)
broken: public(bool)
last_min_dy: public(uint256)
swaps: public(uint256)
@deploy
def __init__(crvusd: address, asset: address, p_o: uint256, f: uint256, p_exec: uint256, m: uint256):
    self.coins = [crvusd, asset]
    self.price_oracle = p_o
    self.fee = f
    self.exec_price = p_exec
    self.dec_mult = m
@external
def set_broken(b: bool):
    self.broken = b
@external
def exchange(i: uint256, j: uint256, dx: uint256, min_dy: uint256, receiver: address) -> uint256:
    assert not self.broken, "broken"
    assert i == 1 and j == 0
    assert extcall IERC20(self.coins[1]).transferFrom(msg.sender, self, dx, default_return_value=True)
    dy: uint256 = dx * self.dec_mult * self.exec_price // 10**18
    self.last_min_dy = min_dy
    self.swaps += 1
    assert dy >= min_dy, "slippage"
    assert extcall IERC20(self.coins[0]).transfer(receiver, dy, default_return_value=True)
    return dy
"""


# --- real-contract deployers (compile once, deploy per test) -----------------

@pytest.fixture(scope="session")
def ctl_deployer():
    return boa.load_partial(CONTROLLER)


@pytest.fixture(scope="session")
def feesplitter_deployer():
    return boa.load_partial(FEESPLITTER)


@pytest.fixture(scope="session")
def token():
    return boa.load_partial(ERC20)


# --- mock deployers (compile once, deploy per test) --------------------------

@pytest.fixture(scope="session")
def fd_mock():
    return boa.loads_partial(FD_MOCK)


@pytest.fixture(scope="session")
def pid_mock():
    return boa.loads_partial(PID_MOCK)


@pytest.fixture(scope="session")
def np_mock():
    return boa.loads_partial(NP_MOCK)


@pytest.fixture(scope="session")
def agg_mock():
    return boa.loads_partial(AGG_MOCK)


@pytest.fixture(scope="session")
def factory_mock():
    return boa.loads_partial(FACTORY_MOCK)


@pytest.fixture(scope="session")
def mr_mock():
    return boa.loads_partial(MR_MOCK)


@pytest.fixture(scope="session")
def splitter_mock():
    return boa.loads_partial(SPLITTER_MOCK)


@pytest.fixture(scope="session")
def vault_mock():
    return boa.loads_partial(VAULT_MOCK)


@pytest.fixture(scope="session")
def handler_mock():
    return boa.loads_partial(HANDLER_MOCK)


@pytest.fixture(scope="session")
def lt_mock():
    return boa.loads_partial(LT_MOCK)


@pytest.fixture(scope="session")
def pool_mock():
    return boa.loads_partial(POOL_MOCK)


@pytest.fixture(scope="session")
def accts():
    return [boa.env.generate_address() for _ in range(5)]
