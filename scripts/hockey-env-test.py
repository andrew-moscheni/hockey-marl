from pettingzoo.test import parallel_api_test
from "./hockey-env"import HockeyMARLEnv

env = HockeyMARLEnv()
parallel_api_test(env, num_cycles=1000)
print("Environment passed all PettingZoo checks!")