# Collective action — frozen interface contract

Everyone builds against this. Do not change it without telling the coordinator.

## New phases

`labor.actions.Phase` gains two phases between MARKET and ACCEPT:

```
PREPARE = 0
MARKET = 1
MEMBERSHIP = 2     # workers: join_collective (bool)
COLLECTIVE = 3     # the collective agent: mode-specific action
ACCEPT = 4
SUBMIT = 5
SETTLE = 6
TERMINATE = 7
```

Under `CollectiveMode.NONE` neither new phase has anyone to act, so the engine
auto-resolves both and the baseline game is bit-for-bit what it is today.
That property is a test.

## Agent name

`COLLECTIVE = "collective"` in `labor.actions`, alongside `PLATFORM`.

## Modes

`labor.config.CollectiveMode`, a str enum:
`NONE`, `DATA_STRIKE`, `COORDINATED_ENTRY`, `ROYALTY_POOL`, `WAGE_STRIKE`.
`GameConfig.collective_mode: str = NONE`. Exactly one mode per run; never combined.

## Membership windows

- `WAGE_STRIKE`: one timestep. Membership is collected every turn and cleared
  at the end of that turn.
- The other three: one competition. Membership is collected only on the turn a
  new contract opens, frozen for the life of that contract, and cleared when
  the contract closes or expires. On turns with no open contract and no new
  contract, nobody is asked.
- `NONE`: nobody is ever asked.

## Actions

```python
@dataclass(frozen=True)
class WorkerMembershipAction:
    join: bool = False

@dataclass(frozen=True)
class CollectiveAction:
    approve: bool = True              # DATA_STRIKE, WAGE_STRIKE
    eligible: tuple[bool, ...] = ()   # COORDINATED_ENTRY, length N
```

`ROYALTY_POOL` has no trainable collective action: the COLLECTIVE phase has no
agent to act, membership alone does the work.

## Enforcement

- `DATA_STRIKE`: `approve=False` masks SUBMIT for every member until the
  contract closes. `approve=True` leaves members free. The decision is taken
  once, at contract opening, and holds for the contract.
- `COORDINATED_ENTRY`: `eligible` is chosen once at contract opening. Members
  not marked eligible have SUBMIT masked for the contract. Eligible members may
  still withhold on their own. The winner keeps the prize.
- `WAGE_STRIKE`: `approve=False` forces every member to refuse in ACCEPT this
  turn. `approve=True` leaves members free.
- `ROYALTY_POOL`: freeze member set C at contract opening. If a member wins
  royalty r, every member of C gains `r / |C|` permanently, effective next
  turn. If an outsider wins they keep r. Lump sum stays with the winner.
  The platform's total royalty obligation is unchanged.

Masking is enforced by the engine, not trusted to the policy. A masked worker's
SUBMIT action is forced to withhold; a masked worker's ACCEPT is forced to
refuse. Both must be visible in `action_mask()`.

## Rewards

Workers and the platform keep their existing economic rewards exactly.
The collective's reward at settlement is **the sum of its current members'
actual worker rewards that turn** — not a separate payout, not double counted.
Membership is snapshotted before contract closure. Empty membership → zero.
Discount: `gamma_worker`.

## Observations

- Worker: existing observation plus `is_member` and, when applicable,
  `collective_approved` / `is_eligible`, and `collective_mode` one-hot.
- Collective: `member_mask`, public market terms (wage, contract terms,
  remaining turns), and members' existing economic observations. **Not**
  outsiders' private progress.
- Platform: gains `member_mask`, visible only *after* the MEMBERSHIP phase,
  usable in later market decisions. Behind `GameConfig.platform_sees_membership`
  (default True).

Fixed-size masks everywhere, for MARL.

## Non-negotiables

- No permanent exclusion, no membership fees, no artificial cooperation bonus.
- Production environment, contracts, costs and termination rules unchanged.
- `CollectiveMode.NONE` reproduces today's game exactly.
