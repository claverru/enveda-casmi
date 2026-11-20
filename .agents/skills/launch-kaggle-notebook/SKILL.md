---
name: launch-kaggle-notebook
description: Push a Kaggle notebook and keep it moving - relaunch it when it sits in the queue or runs far slower than a comparable run. Use every time a notebook is launched on Kaggle.
---

# Launch a Kaggle notebook

Commands run with `uv run --locked kaggle`. At most two GPU notebooks run at once.

Push with `kernels push -p FOLDER` and watch `kernels status NOTEBOOK`. Every push is monitored from the start: run
the push-and-watch script as a background task that ends with the notebook, or arm a watcher on completion, errors and
the script stopping in the same step. Never launch it detached with nothing watching. Relaunch when the notebook is still
`QUEUED` a minute after the push, or has run twice as long as a comparable earlier run:

1. Stop the local watcher by its task id.
2. `kernels delete -y NOTEBOOK`: it ends a queued or running session and frees the slug.
3. Push `FOLDER` again and restart the watcher. Repeat until it runs.

If the delete fails or the run survives it: push under a new slug and title (suffix `-b`), else cancel the
session (`kernels_api_client.cancel_kernel_session`, id from the notebook's `KAGGLE_CONTAINER_NAME`), else
cancel from the website. Ask before deleting another session's notebook.

| Error | Do |
|---|---|
| `already has an active run`, `SaveKernel` `409` | Delete the stalled notebook, push again |
| `SaveKernel` `400` | Shorten the title to 50 characters |
| `Maximum batch GPU session count of 2 reached` | Wait for a GPU notebook to end |
| `kernels.get` denied after a delete | The notebook is gone; push again |
