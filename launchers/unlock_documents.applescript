-- Compiled into "Unlock Documents.app" via osacompile (see README).
-- Double-clicking this runs a single face check (app/pipeline/unlock_documents.py);
-- only unlocks and opens ~/Documents if it's specifically the enrolled owner.
-- `cd` first: double-clicked apps don't start in the project directory, and
-- `python -m app...` needs to be run from there to find the app package.
do shell script "cd /Users/yash/face-access-control && .venv/bin/python -m app.pipeline.unlock_documents > /Users/yash/face-access-control/unlock_documents.log 2>&1"
