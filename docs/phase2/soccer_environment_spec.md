# Phase 2: Single-Go2 Soccer Environment

## Frozen controller

Low-level policy:

- milestone: `low-level-v0.1`
- command interface: `[vx, vy, wz]`
- output: 12 joint targets
- checkpoint weights are frozen during initial soccer validation

## Scene

The initial environment contains:

- one Go2 robot
- one dynamic spherical soccer ball
- a frictional flat field
- two goal openings
- side walls
- split end walls around each goal opening
- goal side walls and back walls

## Initial controller

A deterministic high-level state machine produces velocity commands:

1. turn toward the ball
2. approach the ball
3. align the ball with the target goal
4. move forward and push the ball
5. stop after a goal

## Acceptance tests

### Ball-only physics

- ball rolls and decelerates
- ball does not tunnel through walls
- ball can pass through both goal openings
- ball remains inside the enclosed field otherwise

### Low-level integration

- frozen policy loads without changing observation/action dimensions
- robot remains stable in the soccer scene
- commands retain the expected sign
- contact with the ball does not immediately reset the robot

### Scripted soccer baseline

- robot reaches the ball
- robot makes contact with the ball
- ball moves toward the selected goal
- goal detection fires correctly
- all state transitions are logged

## Metrics

- time to ball contact
- minimum robot-ball distance
- ball displacement
- peak and mean ball speed
- ball-goal alignment error
- number of robot resets
- number of wall contacts
- goal success
