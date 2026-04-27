pip升级

```
python -m pip install --upgrade pip setuptools wheel
```


```
pip install torch==1.12.1+cu116 torchvision==0.13.1+cu116 torchaudio==0.12.1+cu116 --extra-index-url https://download.pytorch.org/whl/cu116



pip install git+https://github.com/IC3Net/IC3Net@69b7e0ce51a79def593abfef1a976f43e5e13f75#subdirectory=ic3net-envs
pip install git+https://github.com/semitable/lb-foraging.git@60939b921e8e9f8ab5affa33c4ad29e916b47d41
pip install git+https://github.com/semitable/multiagent-particle-envs.git@2cef12f72a9192a819ef289646526801c39fb909
pip install git+https://github.com/oxwhirl/smac.git@845b1173c8e38b37f4c67c5a03c6614916fb2f38


pip install -r requirements.txt
```


gym 0.21 和 python3.8不匹配，报错； 降级pip  setuptools
```
pip install setuptools==65.5.0 --force-reinstall
pip install pip==24.0 --force-reinstall
pip install -r requirements.txt
```

可能需要补一个报错
```
 pip install --upgrade "protobuf==3.20.3"
```

实验数据的处理
- 数据是实时写入的
- 绘制曲线很简单
- 确认好实验运行时生成的 unique_token，对应的 JSON 会保存成
···
data/{unique_token}_rewards.json
···
- 绘制命令
···
python utils/plot_rewards.py --exp_name "{unique_token}"

···


实验记录
1. 运行  第二次跑的实验是
···
python3 main.py --config=smpe_mpe --env-config=gymma with env_args.time_limit=25 env_args.key="mpe:SimpleSpread-v0"
···
结果
[INFO 07:36:06] my_main Recent Stats | t_env:   10050000 | Episode:   402000
advantage_mean:            0.3038       agent_grad_norm:           1.5746       critic_grad_norm:        145.9958       critic_loss:               5.3864
ep_length_mean:           25.0000       pg_loss:                   0.1534       pi_max:                    0.8235       return_mean:             -396.8090
return_std:               64.8251       target_mean:              76.7953       td_error_abs:              1.7268       test_ep_length_mean:      25.0000
test_return_mean:        -399.0381      test_return_std:          72.0854       v_taken_mean:             76.4915
[INFO 07:36:07] my_main t_env: 10050250 / 10050000
[INFO 07:36:07] my_main Estimated time left: -. Time passed: 8 hours, 50 minutes, 42 seconds
[INFO 07:36:10] my_main Finished Training
Exiting Main
Stopping all threads
Thread Thread-1 is alive! Is daemon: False
Thread joined
Exiting script
[DEBUG 07:36:15] my_main Finished after 8:50:56.
[INFO 07:36:15] pymarl Completed after 8:50:56
[DEBUG 07:36:15] pymarl Stopping Heartbeat


第三个
···python
python3 main.py --config=smpe_lbf --env-config=gymma with env_args.time_limit=500 env_args.key="rware:rware-tiny-4ag-hard-v1"
···

结果
 my_main t_env: 10005000 / 10050000
[INFO 19:33:25] my_main Estimated time left: 2 minutes, 47 seconds. Time passed: 9 hours, 49 minutes, 1 seconds
t_env: 10035000
[INFO 19:36:12] my_main Recent Stats | t_env:   10050000 | Episode:    20100
advantage_mean:           -0.0527       agent_grad_norm:           0.1775       critic_grad_norm:         59.7599       critic_loss:               8.4221
ep_length_mean:          500.0000       pg_loss:                  -0.1473       pi_max:                    0.3697       return_mean:               0.7200
return_std:                0.8220       target_mean:             -15.0521       td_error_abs:              1.1388       test_ep_length_mean:     500.0000
test_return_mean:          0.6160       test_return_std:           0.7951       v_taken_mean:            -14.9994
[INFO 19:36:23] my_main t_env: 10055000 / 10050000
[INFO 19:36:23] my_main Estimated time left: -. Time passed: 9 hours, 51 minutes, 58 seconds
[INFO 19:37:31] my_main Finished Training
Exiting Main
Stopping all threads
Thread Thread-1 is alive! Is daemon: False
Thread joined
Exiting script
[DEBUG 19:37:36] my_main Finished after 9:53:14.
[INFO 19:37:36] pymarl Completed after 9:53:14
[DEBUG 19:37:36] pymarl Stopping Heartbeat



## 编码特点
- 每个智能体都有自己的VAE模型来进行状态建模
- 使用变分自编码器(VAE)将部分可观察状态编码为隐变量z
- 通过重构损失和KL散度来优化模型
- 支持动作和奖励的联合建模（可选）
- 包含状态标准化处理以提高训练稳定性
- 可以生成内在奖励来引导探索（通过add_intrinsic_rewards方法）

SMPE的状态建模和信念z生成的关键步骤是：
数据收集：
    收集智能体的观察、动作和奖励
    使用经验回放缓冲区存储轨迹
预处理：
    对观察和状态进行标准化
    处理动作的one-hot编码
信念生成：
    通过VAE编码器将观察编码为信念z
    z包含了智能体对环境状态的紧凑表示
模型训练：
    使用重构损失确保z能重建状态
    使用KL散度保持编码的规则性
    可选的动作预测和奖励预测任务
探索机制：
    基于z和观察计算新颖性奖励
    使用SimHash来度量状态的新颖性


命令的执行
```python
 python3 main.py --config=smpe_competitive --env-config=gymma with env_args.key="mpe:SimpleAdversary-v0" env_args.time_limit=25
 python3 main.py --config=smpe_mpe --env-config=gymma with env_args.key="mpe:SimpleAdversary-v0" env_args.time_limit=25

nohup  python3 main.py --config=smpe_mpe --env-config=gymma with env_args.key="mpe:SimpleAdversary-v0" env_args.time_limit=25 > train.log 2>&1 &


# python3 main.py --config=smpe_mpe --env-config=gymma with env_args.time_limit=50 env_args.key="mpe:SimpleSpread-v0"
python3 main.py --config=smpe_mpe --env-config=gymma with env_args.time_limit=100 env_args.key="mpe:SimpleSpread-v0" env_args.num_agents=5

python3 main.py --config=smpe_mpe --env-config=gymma with env_args.time_limit=50 env_args.key="mpe:SimpleSpread-v0" env_args.num_agents=3 seed=2
python3 main.py --config=smpe_mpe --env-config=gymma with env_args.time_limit=25 env_args.key="mpe:SimpleSpread-v0" env_args.num_agents=8 seed=6
python3 main.py --config=smpe_mpe --env-config=gymma with env_args.time_limit=50 env_args.key="mpe:SimpleSpread-v0" env_args.num_agents=4 seed=2



python3 main.py --config=smpe_mpe --env-config=gymma with env_args.key="mpe:SimpleSpread-v0" env_args.num_agents=8 seed=28

nohup  python3 main.py --config=smpe_lbf --env-config=gymma with env_args.time_limit=50 env_args.key="Foraging-5s-12x12-4p-3f-coop-v2" > train.log 2>&1 &


python3 main.py --config=smpe_lbf --env-config=gymma with env_args.time_limit=50 env_args.key="Foraging-12x12-4p-3f-coop-v2"


python3 main.py --config=maa2c --env-config=gymma with env_args.time_limit=50 env_args.key="lbforaging:Foraging-8x8-2p-3f-v2"



python3 main.py --config=smpe_smac --env-config=sc2 with seed=27 disable_belief=True name="Ablation_NoBelief"
python3 main.py --config=smpe_smac --env-config=sc2 with use_w_critic=False name="Ablation_NoDualCritic" seed=39
python3 main.py --config=smpe_smac --env-config=sc2 with use_belief_in_filter=False name="Ablation_NoBelief_in_filter" seed=39



python3 main.py --config=smpe_mpe --env-config=gymma with env_args.time_limit=50 env_args.key="mpe:SimpleSpread-v0" env_args.num_agents=4  name="Ablation_NoDualCritic" seed=2 
python3 main.py --config=smpe_mpe --env-config=gymma with env_args.time_limit=50 env_args.key="mpe:SimpleSpread-v0" env_args.num_agents=4  name="Ablation_NoBelief" seed=2 
python3 main.py --config=smpe_mpe --env-config=gymma with env_args.time_limit=50 env_args.key="mpe:SimpleSpread-v0" env_args.num_agents=4  name="belief_smpe" seed=2 



python3 main.py --config=smpe_mpe --env-config=gymma with disable_belief=True       env_args.key="mpe:SimpleSpread-v0" env_args.num_agents=3  name="smpe2" seed=2 

python3 main.py --config=smpe_mpe --env-config=gymma with env_args.time_limit=50 env_args.key="mpe:SimpleSpread-v0" env_args.num_agents=3  name="smpe2_nums_3" seed=2 

python3 main.py --config=smpe_mpe --env-config=gymma with   env_args.key="mpe:SimpleSpread-v0" env_args.num_agents=3  name="belief_scale_0.2_smpe2_nums_3" seed=2 


python3 main.py --config=smpe_mpe --env-config=gymma with env_args.time_limit=50 env_args.key="mpe:SimpleSpread-v0" env_args.num_agents=5  name="smpe2_num_5" seed=2 


python3 main.py --config=smpe_mpe --env-config=gymma with env_args.time_limit=25 env_args.key="mpe:SimpleSpread-v0" env_args.num_agents=8  name="smpe2_num_8" seed=2 

python3 main.py --config=smpe_smac --env-config=sc2 with disable_belief=True name="smpe2" seed=3

python3 main.py --config=smpe_smac --env-config=sc2 with use_belief_in_filter=False name="no_belief_in_filter" seed=3



python3 main.py --config=smpe_mpe --env-config=gymma with env_args.time_limit=50 env_args.key="mpe:SimpleSpread-v0" env_args.num_agents=5  name="belief_smpe2_5" seed=2 
python3 main.py --config=smpe_mpe --env-config=gymma with env_args.time_limit=50 env_args.key="mpe:SimpleSpread-v0" env_args.num_agents=3  name="belief_smpe2_3" seed=2 








python3 main.py --config=smpe_mpe --env-config=gymma with env_args.time_limit=50 env_args.key="mpe:SimpleSpread-v0" env_args.num_agents=5  name="Ablation_NoAm" seed=4 
python3 main.py --config=smpe_mpe --env-config=gymma with  env_args.key="mpe:SimpleSpread-v0" env_args.num_agents=5  name="Ablation_NoAm" seed=4 

python3 main.py --config=smpe_mpe --env-config=gymma with env_args.time_limit=50 env_args.key="mpe:SimpleSpread-v0" env_args.num_agents=5  name="Ablation_AmNoBelief" seed=2 

python3 main.py --config=smpe_mpe --env-config=gymma with env_args.time_limit=50 env_args.key="mpe:SimpleSpread-v0" env_args.num_agents=5  name="Ablation_NoBelief" seed=2 

python3 main.py --config=smpe_mpe --env-config=gymma with env_args.time_limit=50 env_args.key="mpe:SimpleSpread-v0" env_args.num_agents=5  name="Ablation_NoDualCritic" seed=2 
python3 main.py --config=smpe_mpe --env-config=gymma with  env_args.key="mpe:SimpleSpread-v0" env_args.num_agents=5  name="Ablation_NoAm" seed=4 
python3 main.py --config=smpe_mpe --env-config=gymma with  env_args.key="mpe:SimpleSpread-v0" env_args.num_agents=5  name="Ablation_NoBelief" seed=2 
python3 main.py --config=smpe_mpe --env-config=gymma with env_args.key="mpe:SimpleSpread-v0" env_args.num_agents=5  name="Ablation_AmNoBelief" seed=2 


python3 main.py --config=smpe_mpe --env-config=gymma with   env_args.key="mpe:SimpleSpread-v0" env_args.num_agents=8  name="Add_Belief_Reward" seed=6
python3 main.py --config=smpe_mpe --env-config=gymma with   env_args.key="mpe:SimpleSpread-v0" env_args.num_agents=8  name="Add_Belief_Reward_nums_8" seed=6
python3 main.py --config=smpe_mpe --env-config=gymma with   env_args.key="mpe:SimpleSpread-v0" env_args.num_agents=4  name="Add_Belief_Reward" seed=2
python3 main.py --config=smpe_mpe --env-config=gymma with   env_args.key="mpe:SimpleSpread-v0" env_args.num_agents=4  name="Add_Belief_Reward_nums4" seed=2
python3 main.py --config=smpe_mpe --env-config=gymma with   env_args.key="mpe:SimpleSpread-v0" env_args.num_agents=3 env_args.time_limit=46  name="Add_Belief_Reward_nums_3" seed=2 


python3 main.py --config=smpe_mpe --env-config=gymma with   env_args.key="mpe:SimpleSpread-v0" env_args.num_agents=3 env_args.time_limit=46  name="tvsm_nums_3" seed=2 


python3 main.py --config=smpe_mpe --env-config=gymma with   env_args.key="mpe:SimpleSpread-v0" env_args.num_agents=3    name="adv_prob_0.8" seed=2 

python3 main.py --config=smpe_mpe --env-config=gymma with   env_args.key="mpe:SimpleSpread-v0" env_args.num_agents=5    name="adv_prob_0.8" seed=2 

python3 main.py --config=smpe_mpe --env-config=gymma with   env_args.key="mpe:SimpleSpread-v0" env_args.num_agents=5    name="belief_scale_0.8" seed=2 

python3 main.py --config=maddpg_mpe --env-config=gymma with   env_args.key="mpe:SimpleSpread-v0" env_args.num_agents=5    name="maddpg" seed=2 


python3 main.py --config=smpe_smac --env-config=sc2 with seed=37  name="Ablation_NoAm"
python3 main.py --config=smpe_smac --env-config=sc2 with seed=27   name="Ablation_NoBelief"
python3 main.py --config=smpe_smac --env-config=sc2 with  seed=27   name="Ablation_NoDualCritic"
python3 main.py --config=smpe_smac --env-config=sc2 with   seed=27  name="Ablation_NoBeliefinAm"

python3 main.py --config=smpe_smac --env-config=sc2 with  name="adv_prob_0.8"  seed=37
python3 main.py --config=smpe_smac --env-config=sc2 with  name="belief_scale_0.8"  seed=7


python3 main.py --config=smpe_smac --env-config=sc2 with  name="adv_prob_0.4"  seed=37

python3 main.py --config=smpe_smac --env-config=sc2 with  name="BSMR"  seed=37


python3 main.py --config=smpe_smac --env-config=sc2 with  name="BSMR_9m_vs_8m"  seed=37
python3 main.py --config=smpe_smac --env-config=sc2 with  name="SMPE2_9m_vs_8m"  seed=37


```


## adv_prob
```
<!-- 模型比较差 -->
python main.py --config=smpe_smac --env-config=sc2 with name="adv_prob_0.2"  evaluate=True  checkpoint_path="/home/waq/robust_marl/results/belief_smpe/models/smpe_seed9_4m_vs_3m_2026-02-08 21:27:56.130732/" seed=7
<!-- 模型ok -->
python main.py --config=smpe_smac --env-config=sc2 with name="adv_prob_0.2"  evaluate=True  checkpoint_path="/home/waq/robust_marl/results/belief_smpe/models/smpe_seed5482_4m_vs_3m_2026-01-26 14:15:48.496411/" seed=2
```
python main.py --config=smpe_smac --env-config=sc2 with name="adv_prob_0.2"  evaluate=True  checkpoint_path="/home/waq/robust_marl/results/belief_smpe/models/smpe_seed930809258_7m_vs_6m_2026-01-28 16:13:51.171709/" seed=2

python main.py --config=smpe_smac --env-config=sc2 with name="adv_prob_0.4"  evaluate=True  checkpoint_path="/home/waq/robust_marl/results/belief_smpe/models/smpe_seed930809258_7m_vs_6m_2026-01-28 16:13:51.171709/" seed=2
python main.py --config=smpe_smac --env-config=sc2 with name="adv_prob_0.6"  evaluate=True  checkpoint_path="/home/waq/robust_marl/results/belief_smpe/models/smpe_seed930809258_7m_vs_6m_2026-01-28 16:13:51.171709/" seed=2

<!-- smpe2 -->
python main.py --config=smpe_smac --env-config=sc2 with name="adv_prob_0.2"  evaluate=True  checkpoint_path="/home/waq/robust_marl/results/belief_smpe/models/Ablation_NoBelief_seed27_4m_vs_3m_2026-02-15 10:30:29.492678/" seed=2


python3 main.py --config=smpe_mpe --env-config=gymma with  env_args.key="mpe:SimpleSpread-v0" env_args.num_agents=5  name="test"  evaluate=True   disable_belief=False seed=12 checkpoint_path="/home/waq/robust_marl/results/belief_smpe/models/belief_smpe2_5_seed15_mpe:SimpleSpread-v0_2026-02-20 10:22:51.672554/"



python3 main.py --config=smpe_mpe --env-config=gymma with  env_args.key="mpe:SimpleSpread-v0" env_args.num_agents=3  name="belief_count" seed=2 

- beilief_filter分支的目标：改完VAE和Filter的实现
- beilief_smpe_version_one分支的目标：在有比较好的代码下，继续跑完lbf 和 rware环境