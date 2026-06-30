Two-Student Cache Policy with Minimal Derived Features

0. Motivation

dLLM inference에서는 매 denoising step마다 context가 바뀐다. 따라서 AR LLM처럼 한 번 만든 KV cache를 그대로 고정해서 쓰기 어렵다. 본 방법은 cache decision을 두 단계로 분리한다.

[
\boxed{
\text{Eviction}

\text{token을 cache에 남길지 버릴지 결정}
}
]

[
\boxed{
\text{Refresh}

\text{남아 있는 stale K/V를 지금 fresh로 재계산할지 결정}
}
]

두 decision은 역할이 다르다.

[
\text{Eviction}

\text{availability decision}
]

[
\text{Refresh}

\text{freshness decision}
]

따라서 student도 두 개로 분리한다.

[
f_{\mathrm{ret}}
:
\text{KEEP/DROP을 위한 retention student}
]

[
f_{\mathrm{ref}}
:
\text{REFRESH/REUSE를 위한 refresh student}
]

전체 원칙은 다음이다.

[
\boxed{
\text{expensive offline teacher}
\rightarrow
\text{minimal deployable student}
}
]

즉, teacher는 intervention 또는 full computation으로 강한 supervision을 만들고, inference-time student는 cheap proxy만 사용한다.

⸻

1. 공통 표기와 Loss

표기:

[
i
:
\text{candidate cache token}
]

[
t
:
\text{current denoising step}
]

[
u
:
\text{future denoising step}
]

[
j
:
\text{active query position}
]

[
Q_t
:
\text{step } t \text{에서 active한 unresolved query 집합}
]

[
C_t
:
\text{현재 mixed cache}
]

[
c_i

(K_i,V_i)
:
\text{token } i \text{의 cache representation}
]

dense model이 step (t), query (j)에서 선택한 pseudo-target token을

[
\hat{x}^{\mathrm{dense}}_{t,j}
]

라고 둔다.

공통 loss는 다음과 같다.

[
L_t(\mathrm{state})

\sum_{j \in Q_t}
w_j
\log
p_\theta
\left(
\hat{x}^{\mathrm{dense}}_{t,j}
\mid
x_t ;
\operatorname{PartialForward}(C_t,\mathrm{state})
\right).
]

여기서 (L_t(\mathrm{state}))는 특정 cache state에서 dense model의 선택을 얼마나 잘 따라가는지를 측정하는 loss다.

[
L_t \downarrow
\quad \Rightarrow \quad
\text{approximate cache가 dense model과 유사함}
]

[
L_t \uparrow
\quad \Rightarrow \quad
\text{cache approximation으로 dense behavior에서 멀어짐}
]

intervention은 다음과 같다.

[
\operatorname{DROP}_i
:
\text{token } i \text{의 K/V를 cache에서 제거}
]

[
\operatorname{KEEP}_i
:
\text{token } i \text{를 cache에 유지}
]

[
\operatorname{REUSE}_i
:
\text{token } i \text{의 stale K/V를 그대로 사용}
]

[
\operatorname{REFRESH}_i
:
\text{token } i \text{의 K/V를 현재 context 기준으로 재계산}
]

⸻

2. Student 1: Eviction / Retention

Eviction의 질문은 다음이다.

[
\boxed{
\text{token } i \text{를 cache에서 버리면 미래 step에서 손해가 나는가?}
}
]

즉 eviction은 token의 미래 존재 가치를 예측한다.

⸻

2.1 Retention Teacher

block boundary step (t)에서 token (i)를 drop했을 때와 keep했을 때의 loss 차이를 horizon (H_i)까지 누적한다.

[
T_{\mathrm{ret}}^{\mathrm{fwd}}(i,t)

\sum_{u=t}^{H_i}
\left[
L_u(\operatorname{DROP}_i)

L_u(\operatorname{KEEP}_i)
\right].
]

부호 해석:

[
T_{\mathrm{ret}}^{\mathrm{fwd}}(i,t) > 0
\quad \Rightarrow \quad
\text{DROP하면 loss 증가}
\quad \Rightarrow \quad
\operatorname{KEEP}
]

[
T_{\mathrm{ret}}^{\mathrm{fwd}}(i,t) \le 0
\quad \Rightarrow \quad
\text{DROP해도 손해 없음}
\quad \Rightarrow \quad
\operatorname{DROP} \text{ 가능}
]

이 값을 현재항과 미래꼬리로 분해할 수 있다.

[
T_{\mathrm{ret}}^{\mathrm{fwd}}(i,t)

T_{\mathrm{ret}}^{\mathrm{now}}(i,t)
+
T_{\mathrm{ret}}^{\mathrm{tail}}(i,t),
]

where

[
T_{\mathrm{ret}}^{\mathrm{now}}(i,t)

L_t(\operatorname{DROP}_i)

L_t(\operatorname{KEEP}_i),
]

[
T_{\mathrm{ret}}^{\mathrm{tail}}(i,t)

\sum_{u=t+1}^{H_i}
\left[
L_u(\operatorname{DROP}_i)

L_u(\operatorname{KEEP}_i)
\right].
]

여기서 (T_{\mathrm{ret}}^{\mathrm{tail}})은 현재는 작아 보이지만 미래에 중요해지는 token의 가치를 반영한다.

[
T_{\mathrm{ret}}^{\mathrm{tail}}
\approx
\text{future retention value}
]

즉 eviction은 단순한 현재 attention saliency가 아니라, drop했을 때의 causal future harm을 teacher로 삼는다.

⸻

2.2 Retention Student

offline teacher는 비싸므로 inference에서는 student를 사용한다.

[
\hat{s}_{\mathrm{ret}}(i,t)

f_{\mathrm{ret}}
\left(
\phi_{\mathrm{ret}}(i,t);
\theta_{\mathrm{ret}}
\right).
]

[
\hat{s}_{\mathrm{ret}}(i,t) \uparrow
\quad \Rightarrow \quad
\text{KEEP priority 높음}
]

[
\hat{s}_{\mathrm{ret}}(i,t) \downarrow
\quad \Rightarrow \quad
\text{DROP 가능성 높음}
]

중요한 점은 다음이다.

[
\hat{S}i
\neq
T{\mathrm{ret}}^{\mathrm{fwd}}(i,t).
]

즉 attention은 teacher target이 아니다. Attention은 cheap feature일 뿐이고, student는 causal drop-impact teacher에 calibrate된다.

[
f_{\mathrm{ret}}
\left(
\phi_{\mathrm{ret}}(i,t)
\right)
\approx
T_{\mathrm{ret}}^{\mathrm{fwd}}(i,t).
]

⸻

2.3 Minimal Retention Features

main retention feature는 다음과 같이 최소화한다.

[
\boxed{
\phi_{\mathrm{ret}}^{\mathrm{main}}(i,t)

\left[
\hat{S}_i(t),
\Delta \hat{S}i(t),
d{\mathrm{frontier}}(i,t)
\right]
}
]

각 항은 다음을 의미한다.

⸻

2.3.1 Reader Importance

[
\hat{S}_i(t)

\sum_{j \in Q_t}
\alpha_t(j \rightarrow i).
]

여기서 (\alpha_t(j \rightarrow i))는 step (t)에서 active query (j)가 cache token (i)를 attention한 값이다.

[
\hat{S}_i(t)

\text{현재 active query들이 token } i \text{를 읽는 정도}
]

따라서

[
\hat{S}_i(t)
\approx
\text{cheap reader-utility feature}.
]

단, 이것은 eviction target이 아니다. Eviction target은 (T_{\mathrm{ret}}^{\mathrm{fwd}})이다.

⸻

2.3.2 Reader-Utility Trend / Volatility

[
\Delta \hat{S}_i(t)

\hat{S}_i(t)

\hat{S}_i(t-k).
]

이는 최근 window (k)에서 token (i)의 reader utility가 증가하고 있는지를 나타낸다.

[
\Delta \hat{S}_i(t) > 0
\quad \Rightarrow \quad
\text{token } i \text{가 점점 더 읽히는 중}
]

[
\Delta \hat{S}_i(t) < 0
\quad \Rightarrow \quad
\text{token } i \text{의 reader utility 감소 중}
]

eviction에서 중요한 것은 “지금 읽히는가”뿐 아니라 “곧 읽힐 가능성이 있는가”이다. 따라서 (\Delta \hat{S}_i)는 future utility mismatch를 줄이기 위한 핵심 feature다.

[
\Delta \hat{S}_i
\approx
\text{directional volatility proxy}.
]

비방향성 변동성은 ablation에서 다음과 같이 대체할 수 있다.

[
\operatorname{Var}_k(\hat{S}_i)

\frac{1}{k}
\sum_{\tau=t-k+1}^{t}
\left(
\hat{S}_i(\tau)

\bar{S}_i
\right)^2,
]

[
\bar{S}_i

\frac{1}{k}
\sum_{\tau=t-k+1}^{t}
\hat{S}_i(\tau).
]

그러나 main method에서는 (\Delta\hat{S}_i) 하나만 사용한다.

⸻

2.3.3 Denoising Frontier Distance

[
d_{\mathrm{frontier}}(i,t)

\min_{m \in Q_t}
|i-m|.
]

이는 token (i)가 현재 unresolved mask frontier에 얼마나 가까운지를 나타낸다.

[
d_{\mathrm{frontier}}(i,t) \downarrow
\quad \Rightarrow \quad
\text{현재 denoising 변화의 영향권에 가까움}
]

frontier 근처 token은 다음 step에서 reader utility가 변할 가능성이 높다. 따라서 이는 structural volatility prior로 작동한다.

[
d_{\mathrm{frontier}}(i,t)
\approx
\text{structural future-utility prior}.
]

⸻

2.4 Optional Robustness Anchor: Cache Age

per-candidate reader signals가 완전히 구현되기 전에는 cache age를 robustness anchor로 유지할 수 있다.

[
\operatorname{age}_i(t)

t

\operatorname{lastRefresh}_i.
]

그러면 retention feature는 임시적으로 다음이 된다.

[
\phi_{\mathrm{ret}}^{\mathrm{main+age}}(i,t)

\left[
\hat{S}_i(t),
\Delta \hat{S}i(t),
d{\mathrm{frontier}}(i,t),
\operatorname{age}_i(t)
\right].
]

하지만 최종 main claim에서는 age를 필수 feature로 두기보다 ablation으로 검증한다.

[
\operatorname{age}_i
\in
\text{robustness / ablation feature}.
]

⸻

2.5 Retention Training Objective

teacher target을

[
T_i

T_{\mathrm{ret}}^{\mathrm{fwd}}(i,t)
]

라고 둔다.

Eviction은 top-(k) retention problem이므로 pairwise ranking loss를 사용한다.

[
\mathcal{L}{\mathrm{ret}}(\theta{\mathrm{ret}})

\sum_{\text{decision}}
\sum_{(i,k) \in \Omega_{\mathrm{ret}}}
\mathbf{1}[T_i > T_k]
\cdot
\operatorname{softplus}
\left(

\left(
\hat{s}_{\mathrm{ret}}(i)

\hat{s}_{\mathrm{ret}}(k)
\right)
\right).
]

여기서 (\Omega_{\mathrm{ret}})는 teacher label이 관측된 token pair 집합이다.

[
\operatorname{softplus}(x)

\log(1+\exp(x)).
]

목표는 다음이다.

[
T_i > T_k
\quad \Rightarrow \quad
\hat{s}{\mathrm{ret}}(i) > \hat{s}{\mathrm{ret}}(k).
]

즉 teacher가 더 keep-worthy하다고 판단한 token이 student score에서도 더 높아야 한다.

⸻

2.6 Retention Inference

block (b)의 eviction 후보를 다음처럼 둔다.

[
\operatorname{Cand}_b

(\operatorname{prefix}
\cup
\operatorname{suffix})
\setminus
\operatorname{currentBlock}_b.
]

각 후보 token에 대해 score를 계산한다.

[
\hat{s}_{\mathrm{ret}}(i)

f_{\mathrm{ret}}
\left(
\phi_{\mathrm{ret}}^{\mathrm{main}}(i)
\right),
\quad
i \in \operatorname{Cand}_b.
]

retention ratio를 (r)라 하면 keep budget은

[
k_b

\left\lfloor
|\operatorname{Cand}_b| \cdot r
\right\rfloor.
]

keep set은

[
\operatorname{KEEP}_b

\operatorname{TopK}_{k_b}
\left(
\operatorname{Cand}b;
\hat{s}{\mathrm{ret}}
\right).
]

drop set은

[
\operatorname{DROP}_b

\operatorname{Cand}_b
\setminus
\operatorname{KEEP}_b.
]

cache는 keep index 기준으로 compact한다.

[
K
\leftarrow
\operatorname{Gather}(K,\operatorname{KEEP}_b),
]

[
V
\leftarrow
\operatorname{Gather}(V,\operatorname{KEEP}_b).
]

⸻

3. Student 2: Refresh

Refresh의 질문은 다음이다.

[
\boxed{
\text{kept token } i \text{의 stale K/V를 지금 fresh K/V로 바꾸면 loss가 줄어드는가?}
}
]

즉 refresh는 token의 현재 신선도 가치를 예측한다.

⸻

3.1 Refresh Teacher

refresh teacher target은 같은 step (t)에서 stale K/V를 reuse했을 때와 fresh K/V로 refresh했을 때의 loss 차이다.

[
T_{\mathrm{ref}}(i,t)

L_t(\operatorname{REUSE}_i)

L_t(\operatorname{REFRESH}_i).
]

부호 해석:

[
T_{\mathrm{ref}}(i,t) > 0
\quad \Rightarrow \quad
\operatorname{REFRESH} \text{가 loss를 줄임}
]

[
T_{\mathrm{ref}}(i,t) = 0
\quad \Rightarrow \quad
\operatorname{REFRESH} \text{ 이득 없음}
]

[
T_{\mathrm{ref}}(i,t) < 0
\quad \Rightarrow \quad
\operatorname{REFRESH} \text{가 해로움}
]

따라서 refresh target은 signed target이다.

⸻

3.2 Refresh Gain Approximation

token (i)의 stale cache와 fresh cache를 각각

[
c_i^{\mathrm{stale}},
\quad
c_i^{\mathrm{fresh}}
]

라고 둔다.

cache drift는

[
\Delta c_i

c_i^{\mathrm{fresh}}

c_i^{\mathrm{stale}}.
]

refresh teacher는 다음처럼 쓸 수 있다.

[
T_{\mathrm{ref}}(i,t)

L_t(c_i^{\mathrm{stale}})

L_t(c_i^{\mathrm{fresh}}).
]

1차 Taylor approximation:

[
L_t(c_i^{\mathrm{fresh}})
\approx
L_t(c_i^{\mathrm{stale}})
+
\left\langle
\nabla_{c_i}L_t,
\Delta c_i
\right\rangle.
]

따라서

[
T_{\mathrm{ref}}(i,t)
\approx

\left\langle
\nabla_{c_i}L_t,
\Delta c_i
\right\rangle.
]

이 식은 refresh value가 단순히 drift magnitude가 아니라, gradient와 drift 방향의 signed alignment라는 것을 보여준다.

⸻

3.3 Sensitivity × Drift Bound

Cauchy-Schwarz inequality에 의해

[
\left|
\left\langle
a,b
\right\rangle
\right|
\le
|a|_2
|b|_2.
]

여기서

[
a

\nabla_{c_i}L_t,
\quad
b

\Delta c_i
]

라고 두면

[
\left|
T_{\mathrm{ref}}(i,t)
\right|
\approx
\left|
\left\langle
\nabla_{c_i}L_t,
\Delta c_i
\right\rangle
\right|
\le
\left|
\nabla_{c_i}L_t
\right|_2
\cdot
\left|
\Delta c_i
\right|_2.
]

따라서

[
\boxed{
\left|
T_{\mathrm{ref}}(i,t)
\right|
\le
\operatorname{Sens}_i(t)
\cdot
D_i(t)
}
]

where

[
\operatorname{Sens}_i(t)

\left|
\nabla_{c_i}L_t
\right|_2,
]

[
D_i(t)

\left|
c_i^{\mathrm{fresh}}

c_i^{\mathrm{stale}}
\right|_2.
]

즉 refresh 이득의 크기는 sensitivity와 drift의 곱으로 bound된다.

⸻

3.4 Deployable Proxies

inference에서는 gradient sensitivity와 true drift를 직접 계산할 수 없다. 따라서 cheap proxy를 사용한다.

Drift Proxy: Changed-Context Exposure

[
\hat{E}_i(t)
\approx
D_i(t)

\left|
c_i^{\mathrm{fresh}}

c_i^{\mathrm{stale}}
\right|_2.
]

(\hat{E}_i(t))는 token (i)가 마지막 refresh 이후 변화한 context에 얼마나 노출되었는지를 나타낸다.

새로 unmask된 token 집합을 (M_u)라고 하면, 위치 기반 exposure는 다음처럼 정의할 수 있다.

[
\operatorname{exposure}_i(u)

\sum_{m \in M_u}
\exp
\left(
-\frac{|i-m|}{\lambda}
\right).
]

따라서 누적 changed-context exposure는

[
\hat{E}_i(t)

\sum_{u=\operatorname{lastRefresh}_i+1}^{t}
\operatorname{exposure}_i(u)
]

[

\sum_{u=\operatorname{lastRefresh}i+1}^{t}
\sum{m \in M_u}
\exp
\left(
-\frac{|i-m|}{\lambda}
\right).
]

attention 기반 exposure도 가능하다.

[
\operatorname{exposure}_i(u)

\sum_{m \in M_u}
\alpha_u(m \rightarrow i).
]

핵심은 다음이다.

[
\hat{E}_i(t)

\text{per-candidate drift proxy}.
]

⸻

Sensitivity Proxy: Lagged Reader Attention

true sensitivity는

[
\operatorname{Sens}_i(t)

\left|
\nabla_{c_i}L_t
\right|_2
]

이지만, inference 중 gradient를 계산할 수 없다. 따라서 lagged reader attention을 사용한다.

[
\hat{S}_i(t)

\sum_{j \in Q_t}
\alpha_t(j \rightarrow i).
]

[
\hat{S}_i(t)
\approx
\operatorname{Sens}_i(t).
]

정확히는 (\hat{S}_i(t))는 gradient sensitivity가 아니라 reader-sensitivity proxy다.

[
\hat{S}_i(t)

\text{per-candidate sensitivity proxy}.
]

⸻

3.5 Minimal Refresh Features

bound에서 직접 유도된 minimal refresh feature는 다음이다.

[
\boxed{
\phi_{\mathrm{ref}}^{\mathrm{main}}(i,t)

\left[
\hat{E}_i(t),
\hat{S}_i(t),
\hat{E}_i(t)\hat{S}_i(t)
\right]
}
]

각 항의 의미:

[
\hat{E}_i(t)

\text{drift proxy}
]

[
\hat{S}_i(t)

\text{sensitivity proxy}
]

[
\hat{E}_i(t)\hat{S}_i(t)

\text{drift} \times \text{sensitivity bound proxy}
]

이는 다음 bound와 직접 연결된다.

[
\left|
T_{\mathrm{ref}}(i,t)
\right|
\le
\operatorname{Sens}_i(t)
\cdot
D_i(t).
]

따라서 (\hat{E}_i\hat{S}_i)는 hand-crafted feature가 아니라 bound-derived proxy다.

⸻

3.6 Minimal Refresh Scorer

refresh target이 drift-sensitivity interaction 구조를 가지므로 deep MLP보다 단순한 scorer가 더 자연스럽다.

scalar proxy를 쓸 경우:

[
\hat{s}_{\mathrm{ref}}(i,t)

w_E \hat{E}_i(t)
+
w_S \hat{S}i(t)
+
w{ES}
\hat{E}_i(t)\hat{S}_i(t)
+
b.
]

vector proxy를 쓸 경우 bilinear scorer를 사용할 수 있다.

[
\hat{s}_{\mathrm{ref}}(i,t)

w_E^\top \hat{E}_i(t)
+
w_S^\top \hat{S}_i(t)
+
\hat{E}_i(t)^\top
W
\hat{S}_i(t)
+
b.
]

의미는 다음이다.

[
\hat{s}_{\mathrm{ref}}(i,t) > 0
\quad \Rightarrow \quad
\text{refresh 이득 예측}
]

[
\hat{s}_{\mathrm{ref}}(i,t) \le 0
\quad \Rightarrow \quad
\text{reuse 선호 또는 refresh 불필요}
]

⸻

3.7 Refresh Training Objective

teacher target을

[
T_i

T_{\mathrm{ref}}(i,t)
]

라고 둔다.

Refresh는 ranking과 sign preservation이 모두 필요하다.

Ranking loss:

[
\mathcal{L}_{\mathrm{ref}}^{\mathrm{rank}}

\sum_{(i,k) \in \Omega_{\mathrm{ref}}}
\operatorname{softplus}
\left(

\operatorname{sign}(T_i-T_k)
\left(
\hat{s}_{\mathrm{ref}}(i)

\hat{s}_{\mathrm{ref}}(k)
\right)
\right).
]

Signed regression loss:

[
\mathcal{L}_{\mathrm{ref}}^{\mathrm{reg}}

\sum_{(i,t) \in \Omega_{\mathrm{ref}}}
\rho
\left(
\hat{s}_{\mathrm{ref}}(i,t)

T_{\mathrm{ref}}(i,t)
\right).
]

Sign label:

[
y_i(t)

\mathbf{1}
\left[
T_{\mathrm{ref}}(i,t) > 0
\right].
]

Sign preservation loss:

[
\mathcal{L}_{\mathrm{ref}}^{\mathrm{sign}}

\operatorname{BCE}
\left(
\sigma
\left(
\frac{
\hat{s}_{\mathrm{ref}}(i,t)
}{\gamma}
\right),
y_i(t)
\right).
]

Total loss:

[
\mathcal{L}_{\mathrm{ref}}

\mathcal{L}{\mathrm{ref}}^{\mathrm{rank}}
+
\lambda{\mathrm{reg}}
\mathcal{L}{\mathrm{ref}}^{\mathrm{reg}}
+
\lambda{\mathrm{sign}}
\mathcal{L}_{\mathrm{ref}}^{\mathrm{sign}}.
]

목표는 다음이다.

[
T_{\mathrm{ref}}(i,t)

T_{\mathrm{ref}}(k,t)
\quad \Rightarrow \quad
\hat{s}_{\mathrm{ref}}(i,t)

\hat{s}_{\mathrm{ref}}(k,t),
]

그리고 동시에

[
T_{\mathrm{ref}}(i,t) > 0
\quad \Rightarrow \quad
\hat{s}_{\mathrm{ref}}(i,t) > 0,
]

[
T_{\mathrm{ref}}(i,t) < 0
\quad \Rightarrow \quad
\hat{s}_{\mathrm{ref}}(i,t) < 0.
]

⸻

3.8 Refresh Inference

Refresh는 eviction에서 살아남은 token에 대해서만 수행한다.

[
i \in \operatorname{KEEP}_b.
]

각 kept token에 대해 refresh score를 계산한다.

[
\hat{s}_{\mathrm{ref}}(i,t)

f_{\mathrm{ref}}
\left(
\phi_{\mathrm{ref}}^{\mathrm{main}}(i,t)
\right).
]

threshold를 통과한 token만 refresh 후보가 된다.

[
\operatorname{Eligible}_{\mathrm{ref}}(t)

\left{
i \in \operatorname{KEEP}b
:
\hat{s}{\mathrm{ref}}(i,t) > \tau_{\mathrm{ref}}
\right}.
]

refresh budget을 (B_t)라고 하면

[
\operatorname{REFRESH}_t

\operatorname{TopK}{B_t}
\left(
\operatorname{Eligible}{\mathrm{ref}}(t);
\hat{s}_{\mathrm{ref}}
\right).
]

reuse set은

[
\operatorname{REUSE}_t

\operatorname{KEEP}_b
\setminus
\operatorname{REFRESH}_t.
]

추론 시에는 oracle (T_{\mathrm{ref}})를 알 수 없다. 따라서 rule은 반드시 student score 기준이어야 한다.

[
\hat{s}{\mathrm{ref}}(i,t)
\le
\tau{\mathrm{ref}}
\quad \Rightarrow \quad
\text{do not refresh}.
]

⸻

4. Critical Implementation Requirement: Per-Candidate Signals

minimal feature set이 성립하려면 (\hat{S}_i)와 (\hat{E}_i)가 반드시 per-candidate signal이어야 한다.

[
\hat{S}i(t)
\neq
\hat{S}{\mathrm{record}}(t)
]

[
\hat{E}i(t)
\neq
\hat{E}{\mathrm{record}}(t)
]

즉 같은 step의 모든 candidate에 동일한 scalar를 broadcast하면 안 된다.

잘못된 형태:

[
\hat{S}_1(t)

\hat{S}_2(t)

\cdots

\hat{S}_N(t)
]

[
\hat{E}_1(t)

\hat{E}_2(t)

\cdots

\hat{E}_N(t)
]

이 경우 token 간 ranking에 필요한 변별력이 사라진다.

[
\operatorname{rank}
\left(
\hat{s}(1),\ldots,\hat{s}(N)
\right)
]

이 실제로는 (\hat{S})나 (\hat{E})가 아니라 metadata에 의해 결정된다.

따라서 minimal set 적용 순서는 다음이다.

[
\boxed{
1.
\quad
\hat{S}_i,\hat{E}_i
\text{를 per-candidate화}
}
]

[
\boxed{
2.
\quad
\phi_{\mathrm{ret}}^{\mathrm{main}},
\phi_{\mathrm{ref}}^{\mathrm{main}}
\text{ 적용}
}
]

[
\boxed{
3.
\quad
age, position, step, previous score 등은 ablation에서만 평가
}
]

per-candidate화가 완료되기 전에는 다음 feature를 제거하면 안 된다.

[
\operatorname{age}_i,
\operatorname{position}i,
d{\mathrm{frontier}}(i,t).
]

이들은 임시적으로 token-level 변별력을 제공하는 robustness anchor다. 그러나 최종 방법의 핵심 feature로 주장하지 않는다.

⸻

5. Features Moved to Ablation

다음 feature는 main method에서 제외하고 ablation 또는 appendix로 내린다.

[
\operatorname{position}_i
]

[
\operatorname{blockIdx}_b
]

[
\operatorname{lastRefresh}_i
]

[
\operatorname{prevProxyScore}_i
]

[
t
]

[
\operatorname{Var}_k(\hat{S}_i)
\quad
\text{when }
\Delta\hat{S}_i
\text{ is already used}
]

이유는 다음과 같다.

[
\operatorname{lastRefresh}_i
\approx
\operatorname{age}_i
]

[
\operatorname{position}_i,
\operatorname{blockIdx}_b,
t
]

는 dataset 또는 sequence bias를 학습할 수 있으므로 main feature로 두면 일반성 공격을 받을 수 있다.

[
\operatorname{prevProxyScore}_i
]

는 temporal smoothing에는 도움이 될 수 있으나, teacher 수식에서 직접 유도된 feature는 아니다.

따라서 최종 주장은 다음과 같이 제한한다.

[
\boxed{
\text{main feature는 teacher 수식에서 유도된 최소 proxy만 사용한다.}
}
]

⸻

6. Ablation Plan

최종 feature set은 논증만으로 확정하지 않고 ablation으로 검증한다.

6.1 Retention Feature Ablation

Retention teacher와 student의 alignment를 다음 metric으로 평가한다.

[
\operatorname{Spearman}
\left(
\hat{s}{\mathrm{ret}},
T{\mathrm{ret}}^{\mathrm{fwd}}
\right)
]

[
\operatorname{NDCG@K}
\left(
\hat{s}{\mathrm{ret}},
T{\mathrm{ret}}^{\mathrm{fwd}}
\right)
]

[
\operatorname{Jaccard@K}
\left(
\operatorname{TopK}(\hat{s}{\mathrm{ret}}),
\operatorname{TopK}(T{\mathrm{ret}}^{\mathrm{fwd}})
\right)
]

ablation sequence:

[
[\hat{S}]
]

[
[\hat{S},\Delta\hat{S}]
]

[
[\hat{S},\Delta\hat{S},d_{\mathrm{frontier}}]
]

[
[\hat{S},\Delta\hat{S},d_{\mathrm{frontier}},\operatorname{age}]
]

[
[\text{all metadata}]
]

목표는 다음을 보이는 것이다.

[
[\hat{S},\Delta\hat{S},d_{\mathrm{frontier}}]
]

에서 teacher alignment가 대부분 포화되고, metadata 추가 이득은 작아야 한다.

⸻

6.2 Refresh Feature Ablation

Refresh teacher와 student의 alignment를 다음 metric으로 평가한다.

[
\operatorname{Spearman}
\left(
\hat{s}{\mathrm{ref}},
T{\mathrm{ref}}
\right)
]

[
\operatorname{NDCG@B}
\left(
\hat{s}{\mathrm{ref}},
T{\mathrm{ref}}
\right)
]

[
\operatorname{SignAcc}

\Pr
\left[
\operatorname{sign}
\left(
\hat{s}_{\mathrm{ref}}
\right)

\operatorname{sign}
\left(
T_{\mathrm{ref}}
\right)
\right]
]

ablation sequence:

[
[\hat{E}]
]

[
[\hat{S}]
]

[
[\hat{E},\hat{S}]
]

[
[\hat{E},\hat{S},\hat{E}\hat{S}]
]

[
[\hat{E},\hat{S},\hat{E}\hat{S},\text{metadata}]
]

목표는 다음을 보이는 것이다.

[
[\hat{E},\hat{S},\hat{E}\hat{S}]
]

가 refresh teacher의 rank와 sign을 충분히 설명하고, metadata 추가 이득은 제한적이어야 한다.

⸻

7. Integrated Inference Loop

전체 추론은 eviction이 먼저, refresh가 나중이다.

7.1 Prefill

[
C_0

\operatorname{PrefillKV}
\left(
x_{\mathrm{prompt}}
\right).
]

초기 metadata:

[
\operatorname{age}_i(0)=0,
]

[
\hat{E}_i(0)=0,
]

[
\operatorname{lastRefresh}_i=0.
]

⸻

7.2 Block Boundary Eviction

[
\operatorname{Cand}_b

(\operatorname{prefix}
\cup
\operatorname{suffix})
\setminus
\operatorname{currentBlock}_b.
]

[
\hat{s}_{\mathrm{ret}}(i)

f_{\mathrm{ret}}
\left(
[
\hat{S}_i,
\Delta\hat{S}i,
d{\mathrm{frontier}}(i)
]
\right).
]

[
k_b

\left\lfloor
|\operatorname{Cand}_b|r
\right\rfloor.
]

[
\operatorname{KEEP}_b

\operatorname{TopK}_{k_b}
\left(
\operatorname{Cand}b;
\hat{s}{\mathrm{ret}}
\right).
]

[
\operatorname{DROP}_b

\operatorname{Cand}_b
\setminus
\operatorname{KEEP}_b.
]

[
K
\leftarrow
\operatorname{Gather}(K,\operatorname{KEEP}_b),
]

[
V
\leftarrow
\operatorname{Gather}(V,\operatorname{KEEP}_b).
]

⸻

7.3 Step-wise Refresh

For each step (t) inside block (b):

[
\hat{s}_{\mathrm{ref}}(i,t)

w_E \hat{E}_i(t)
+
w_S \hat{S}i(t)
+
w{ES}
\hat{E}_i(t)\hat{S}_i(t)
+
b,
\quad
i \in \operatorname{KEEP}_b.
]

[
\operatorname{Eligible}_{\mathrm{ref}}(t)

\left{
i \in \operatorname{KEEP}b
:
\hat{s}{\mathrm{ref}}(i,t)>\tau_{\mathrm{ref}}
\right}.
]

[
\operatorname{REFRESH}_t

\operatorname{TopK}{B_t}
\left(
\operatorname{Eligible}{\mathrm{ref}}(t);
\hat{s}_{\mathrm{ref}}
\right).
]

[
\operatorname{REUSE}_t

\operatorname{KEEP}_b
\setminus
\operatorname{REFRESH}_t.
]

Partial forward:

[
\operatorname{PartialForward}
\left(
\operatorname{activeFresh}
+
\operatorname{REFRESH}_t
+
\operatorname{REUSE}_t
\right).
]

unmask:

[
x_{t+1}

\operatorname{Unmask}
\left(
x_t,
Q_t,
p_\theta(\cdot \mid x_t,C_t)
\right).
]

⸻

7.4 Bookkeeping

For refreshed tokens:

[
i \in \operatorname{REFRESH}_t
\quad \Rightarrow \quad
\operatorname{age}_i(t+1)=0,
]

[
i \in \operatorname{REFRESH}_t
\quad \Rightarrow \quad
\hat{E}_i(t+1)=0,
]

[
i \in \operatorname{REFRESH}_t
\quad \Rightarrow \quad
\operatorname{lastRefresh}_i=t.
]

For reused tokens:

[
i \in \operatorname{REUSE}_t
\quad \Rightarrow \quad
\operatorname{age}_i(t+1)

\operatorname{age}_i(t)+1,
]

[
i \in \operatorname{REUSE}_t
\quad \Rightarrow \quad
\hat{E}_i(t+1)

\hat{E}_i(t)
+
\operatorname{exposure}_i(t).
]

⸻

8. Final Summary

본 방법의 핵심 teacher는 두 개다.

Eviction teacher:

[
\boxed{
T_{\mathrm{ret}}^{\mathrm{fwd}}(i,t)

\sum_{u=t}^{H_i}
\left[
L_u(\operatorname{DROP}_i)

L_u(\operatorname{KEEP}_i)
\right]
}
]

이는 token (i)를 drop했을 때의 미래 누적 손해다.

Refresh teacher:

[
\boxed{
T_{\mathrm{ref}}(i,t)

L_t(\operatorname{REUSE}_i)

L_t(\operatorname{REFRESH}_i)
}
]

이는 stale K/V를 reuse하는 것보다 fresh K/V로 refresh했을 때 얻는 signed gain이다.

Refresh gain은 다음처럼 근사된다.

[
\boxed{
T_{\mathrm{ref}}(i,t)
\approx

\left\langle
\nabla_{c_i}L_t,
c_i^{\mathrm{fresh}}

c_i^{\mathrm{stale}}
\right\rangle
}
]

그리고 그 크기는 다음으로 bound된다.

[
\boxed{
\left|
T_{\mathrm{ref}}(i,t)
\right|
\le
\underbrace{
\left|
\nabla_{c_i}L_t
\right|2
}{\text{sensitivity}}
\cdot
\underbrace{
\left|
c_i^{\mathrm{fresh}}

c_i^{\mathrm{stale}}
\right|2
}{\text{drift}}
}
]

따라서 minimal student feature는 다음과 같다.

Retention:

[
\boxed{
\phi_{\mathrm{ret}}^{\mathrm{main}}

[
\hat{S}_i,
\Delta\hat{S}i,
d{\mathrm{frontier}}(i)
]
}
]

Refresh:

[
\boxed{
\phi_{\mathrm{ref}}^{\mathrm{main}}

[
\hat{E}_i,
\hat{S}_i,
\hat{E}_i\hat{S}_i
]
}
]

한 줄 요약:

[
\boxed{
\text{Eviction}

\text{future drop-impact calibrated by reader utility and volatility}
}
]

[
\boxed{
\text{Refresh}

\text{bound-derived drift} \times \text{sensitivity correction}
}
]

그리고 가장 중요한 구현 전제는 다음이다.

[
\boxed{
\hat{S}_i,\hat{E}_i
\text{ must be per-candidate signals.}
}
]

record-level mean broadcast 상태에서는 minimal feature set이 성립하지 않는다.