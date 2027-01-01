# noruma-plan

Plan-mode state machine (`EnterPlanMode` / `ExitPlanMode`) allowing read-only exploration before transitioning to implementation upon approval.

## Main Types

- `Controller`, `Mode`, `Approval`, `Approver`, `approver`
- `enter_tool`, `exit_tool`, `tools`

## Usage

```rust,no_run
use std::sync::Arc;
use noruma_plan::{Approval, Controller, Mode, approver, tools};

let ctrl = Arc::new(Controller::new(Mode::Plan, Mode::Default));
let _plan_tools = tools(
    &ctrl,
    Some(approver(|_ctx, _plan| {
        Box::pin(async {
            Approval {
                approved: true,
                feedback: String::new(),
            }
        })
    })),
);
```
