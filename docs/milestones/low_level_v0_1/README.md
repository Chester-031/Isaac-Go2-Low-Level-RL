# Go2 Low-Level Locomotion v0.1

## Status

Frozen low-level locomotion milestone using one shared command-conditioned
policy.

The policy accepts:

- forward velocity `vx`
- lateral velocity `vy`
- yaw rate `wz`

and outputs 12 Go2 joint targets.

## Verified behaviors

The deterministic acceptance sequence executes:

1. stand
2. forward
3. backward
4. left lateral motion
5. right lateral motion
6. left turn
7. right turn
8. stop

All acceptance segments completed without environment resets.

## Known limitations

- Forward motion uses a lower-than-desired body posture.
- Left-yaw tracking is weaker than right-yaw tracking.
- External disturbance recovery is not yet part of this milestone.

## Artifacts

The trained checkpoint and acceptance video are distributed as release
assets rather than normal Git objects.

The repository contains their SHA-256 checksums and the full deterministic
acceptance summary.
