-- Compiled into "Lock Documents.app" via osacompile (see README).
-- Double-clicking this re-locks ~/Documents (app/pipeline/lock_documents.py).
-- No face check needed to close it back up, only to open it.
-- `cd` first: double-clicked apps don't start in the project directory, and
-- `python -m app...` needs to be run from there to find the app package.
do shell script "cd /Users/yash/face-access-control && .venv/bin/python -m app.pipeline.lock_documents > /Users/yash/face-access-control/lock_documents.log 2>&1"
