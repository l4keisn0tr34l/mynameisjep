#!/bin/bash
# Run a script with the DIAMOND venv's CUDA torch (2.4.1+cu121, numpy 1.26) and the job6 venv's dm_control/mujoco appended.
exec ~/ext_repos/diamond_job/venv/bin/python -B -c "
import sys,runpy
sp=[p for p in sys.path if 'job6/venv' in p]; [sys.path.remove(p) for p in sp]; sys.path+=sp
sys.path.insert(0,'$HOME/ext_repos/job6/venv/lib/python3.12/site-packages') if not sp else None
sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name='__main__')" "$@"
