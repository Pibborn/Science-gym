cd Science-gym
export PYTHONPATH=$PYTHONPATH:$(pwd)
source ~/.virtualenvs/Science-gym_venv/bin/activate

/home/jbrugger/.virtualenvs/Science-gym_venv/bin/python3.12  threshold_and_save.py --env basketball --context  1 > results/noise_0_3_MSE/BASKETBALL.txt
/home/jbrugger/.virtualenvs/Science-gym_venv/bin/python3.12  threshold_and_save.py --env sirv --context  1 > results/noise_0_3_MSE/SIRV.txt
/home/jbrugger/.virtualenvs/Science-gym_venv/bin/python3.12  threshold_and_save.py --env lagrange --context  1 > results/noise_0_3_MSE/LAGRANGE.txt
/home/jbrugger/.virtualenvs/Science-gym_venv/bin/python3.12  threshold_and_save.py --env plane --context  1 > results/noise_0_3_MSE/PLANE.txt
