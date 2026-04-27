<!--             
<style>
  .texttt {
    font-family: Consolas;
    font-size: 1em;
    color: teal;
    letter-spacing: 0;
  }
</style> -->

<h1 align="center">
  <span style="color: teal; font-family: Consolas;"></span> Bayesian Belief and State Modeling for Robust Multi-Agent Reinforcement Learning
</h1>

<div align="center">
  <b>BSMR</b>: Bayesian Belief and Robust State Modeling for Byzantine-Resilient Cooperative MARL
</div>


![BSMR framework](utils/figure/BSMR.png)



### Abstract

> To address representation poisoning and excessive conservatism in partially observable cooperative settings where incomplete information and Byzantine failures coexist, we propose **BSMR**, a multi-agent reinforcement learning algorithm based on **Bayesian belief** and **robust state modeling**. At the modeling level, BSMR explicitly incorporates potential Byzantine behavior into decentralized partially observable Markov decision processes through Harsanyi-type variables, resulting in a **Soft-Belief Byzantine Adversarial Robust Dec-POMDP (SBAR-Dec-POMDP)**. It uses continuous Bayesian beliefs to characterize posterior uncertainty over neighbor types, providing a unified probabilistic formulation for selective cooperation and defense. At the perception level, BSMR introduces belief-conditioned variational state modeling and a belief-gated information filtering mechanism. A belief-constrained robust ELBO extracts denoised latent states from noisy local observations, while low-trust neighbor information is softly isolated to suppress representation contamination caused by adversarial perturbations. At the decision level, BSMR develops a belief-enhanced dual-stream Actor--Critic architecture that evaluates value contributions from both task-return and robustness perspectives. Experiments under multiple attack settings in **SMAC** and **MPE** show that BSMR identifies Byzantine agents and outperforms representative robust MARL baselines in cooperative efficiency, training stability, and state-representation purity.

### Highlights

- **Bayesian neighbor reliability inference**: estimates the posterior probability that each neighbor is Byzantine from local interaction histories.
- **Belief-gated state purification**: uses posterior beliefs as soft trust signals to suppress suspicious neighbor information before state representation learning.
- **Belief-conditioned variational state modeling**: learns denoised latent states through a robust ELBO under partial observability and adversarial disturbance.
- **Dual-stream robust Actor--Critic**: jointly evaluates task utility and robustness, feeding value supervision back into filtering and representation modules.
- **Ex interim robust learning**: supports belief-conditioned robust decision making instead of overly conservative prior-only minimax optimization.

### Method Overview

BSMR is built as a closed-loop robust MARL framework with three tightly coupled modules:

1. **Bayesian Belief Inference Module**  
   Each agent infers a continuous posterior belief over neighbor types:
   \[
   b_t^i = q_{\psi_{\mathrm{belief}}}(\theta_{-i}\mid h_t^i),
   \]
   where \(b_t^i\) represents the probability that a neighbor is Byzantine.

2. **Belief-Gated Variational State Modeling Module**  
   Each agent learns a compact and purified latent state representation through a belief-conditioned variational posterior:
   \[
   z_t^i \sim q_{\omega_i}(z_t^i \mid o_t^i, b_t^i),
   \]
   where the inferred belief \(b_t^i\) guides the encoder to focus on reliable information under partial observability and Byzantine disturbance.

   To further suppress adversarial contamination, the belief is transformed into trust-aware filtering weights for neighboring agents:
   \[
   w_j^i = \sigma(\phi_i^w(o_j,b_t^i)),
   \]
   where lower trust weights softly attenuate suspicious or unreliable neighbor information. The filtered observations are then encoded into purified latent states, which serve as robust inputs for downstream policy learning and value estimation.



3. **Belief-Enhanced Dual-Stream Actor--Critic Module**  
   BSMR learns policies from purified latent states and posterior beliefs, while dual critic branches provide value supervision for both cooperative task return and robustness-aware representation learning.

### Environments

BSMR is evaluated on cooperative MARL benchmarks with Byzantine disturbance:

- **SMAC**: `4m_vs_3m`, `7m_vs_6m`, `9m_vs_8m`
- **MPE**: `simple_spread` with different numbers of agents

### SMAC command line

```bash
python3 main.py --config=bsmr_smac --env-config=sc2 with  seed=3
```

### MPE command line

```bash
python3 main.py --config=bsmr_mpe --env-config=gymma with env_args.key="mpe:SimpleSpread-v0" env_args.num_agents=3  name="bsmr" seed=2 
```


```bash
python3 main.py --config=bsmr_mpe --env-config=gymma with env_args.key="mpe:SimpleSpread-v0" env_args.num_agents=3  name="bsmr" seed=8
```

> Note: Please adjust the environment keys, attack settings, and config file names according to the released code structure of this repository.

### Main Results

Across SMAC and MPE, BSMR consistently improves robustness and training stability under Byzantine interference. The full model achieves strong performance on SMAC and shows stable convergence on larger MPE tasks. Ablation studies show that removing belief inference, belief-gated filtering, belief conditioning, or the dual critic degrades performance, confirming that BSMR's robustness comes from the synergy of posterior inference, state purification, and value-guided optimization.

 

 