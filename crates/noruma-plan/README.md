# noruma-plan

Plan-mode state machine (`EnterPlanMode` / `ExitPlanMode`) allowing read-only exploration before transitioning to implementation upon approval.

## Main Types

- `Controller`, `Mode`, `Approval`, `Approver`, `approver`
- `enter_tool`, `exit_tool`, `tools`

## Usage

```rust
use noruma_plan::{Approval, Controller, approver, tools};

let ctrl = Controller::new("plan", "default");
let _plan_tools = tools(&ctrl, Some(approver(|_ctx, _plan| async { Approval::approved() })));
```
