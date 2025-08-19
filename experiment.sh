cd Science-gym
export PYTHONPATH=$PYTHONPATH:$(pwd)
source ~/.virtualenvs/Science-gym_venv/bin/activate

# SAC DROPFRICTION classic SAC pysr
/home/jbrugger/.virtualenvs/Science-gym_venv/bin/python3.12  threshold_and_save.py --env basketball --context  1 > results/noise_0_1_MSE/BASKETBALL.txt
/home/jbrugger/.virtualenvs/Science-gym_venv/bin/python3.12  threshold_and_save.py --env sirv --context  1 > results/noise_0_1_MSE/SIRV.txt
/home/jbrugger/.virtualenvs/Science-gym_venv/bin/python3.12  threshold_and_save.py --env lagrange --context  1 > results/noise_0_1_MSE/LAGRANGE.txt
#/home/jbrugger/.virtualenvs/Science-gym_venv/bin/python3.12  threshold_and_save.py --env plane --context  1 > results/noise_0_1_MSE/PLANE.txt
