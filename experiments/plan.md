아래처럼 수식은 전부 LaTeX display math로 다시 정리하면 가독성이 훨씬 좋아집니다. 그대로 문서에 붙여도 되는 형태로 썼습니다.

Two-Student Cache Policy: Eviction → Refresh

0. 공통 기반

표기:

* i: cache 후보 token
* t: 현재 denoising step
* u: 미래 step index
* j: active query token
* b: 현재 block
* Q_t: step t에서 active한 unresolved mask 집합
* C_t: 현재 mixed cache
* c_i: token i의 cache representation, 즉 c_i = (K_i, V_i)

공통 loss는 dense model의 선택을 pseudo-target으로 둔다.

L_t(\text{state})
=
-\sum_{j \in Q_t}
w_j
\log
p_\theta
\left(
\hat{x}^{\mathrm{dense}}_{t,j}
\mid
x_t ;
\operatorname{PartialForward}(C_t, \text{state})
\right).

여기서 \hat{x}^{\mathrm{dense}}_{t,j}는 모든 K/V를 fresh하게 계산한 dense model이 step t, query j에서 선택한 token이다.

즉,

L_t(\text{state})

는 특정 cache state에서 dense model의 선택을 얼마나 잘 따라가는지를 측정하는 cross-entropy loss다.

해석은 다음과 같다.

L_t \downarrow
\quad \Rightarrow \quad
\text{approximate cache가 dense model과 유사하게 행동함}

L_t \uparrow
\quad \Rightarrow \quad
\text{cache approximation 때문에 dense model과 달라짐}

세 가지 intervention을 정의한다.

\operatorname{DROP}_i:
\quad
\text{token } i \text{의 K/V를 attention에서 제거}

\operatorname{REUSE}_i:
\quad
\text{token } i \text{의 stale K/V를 그대로 사용}

\operatorname{REFRESH}_i:
\quad
\text{token } i \text{의 K/V를 현재 context 기준으로 재계산}

⸻

1. Student 1: Eviction / Retention

Eviction의 질문은 다음과 같다.

\text{token } i \text{를 cache에서 버려도 되는가?}

즉 eviction은 token의 존재 가치를 판단한다.

⸻

1.1 Eviction teacher target

block boundary의 step t에서 token i를 drop했을 때와 keep했을 때의 loss 차이를 미래 horizon까지 누적한다.

T_{\mathrm{ret}}^{\mathrm{fwd}}(i,t)
=
\sum_{u=t}^{H_i}
\left[
L_u(\operatorname{DROP}_i)
-
L_u(\operatorname{KEEP}_i)
\right].

여기서 H_i는 token i에 대한 eviction decision이 영향을 미치는 horizon이다. 보통 다음 eviction boundary까지, 또는 token lifetime 끝까지로 둘 수 있다.

부호 해석은 다음과 같다.

T_{\mathrm{ret}}^{\mathrm{fwd}}(i,t) > 0
\quad \Rightarrow \quad
\operatorname{KEEP}

T_{\mathrm{ret}}^{\mathrm{fwd}}(i,t) \le 0
\quad \Rightarrow \quad
\operatorname{DROP} \text{ 가능}

왜냐하면

L_u(\operatorname{DROP}_i)
-
L_u(\operatorname{KEEP}_i)
> 0

이면 token i를 버렸을 때 loss가 더 크다는 뜻이므로, token i는 cache에 남겨야 한다.

반대로

L_u(\operatorname{DROP}_i)
-
L_u(\operatorname{KEEP}_i)
\le 0

이면 token i를 버려도 손해가 없거나, 오히려 버리는 편이 더 낫다는 뜻이다.

⸻

1.2 즉시항과 미래꼬리

Eviction value는 현재 step의 손해와 미래 손해로 나눌 수 있다.

T_{\mathrm{ret}}^{\mathrm{fwd}}(i,t)
=
\underbrace{
L_t(\operatorname{DROP}_i)
-
L_t(\operatorname{KEEP}_i)
}_{T_{\mathrm{ret}}^{\mathrm{now}}(i,t)}
+
\underbrace{
\sum_{u=t+1}^{H_i}
\left[
L_u(\operatorname{DROP}_i)
-
L_u(\operatorname{KEEP}_i)
\right]
}_{T_{\mathrm{ret}}^{\mathrm{tail}}(i,t)}.

따라서

T_{\mathrm{ret}}^{\mathrm{fwd}}(i,t)
=
T_{\mathrm{ret}}^{\mathrm{now}}(i,t)
+
T_{\mathrm{ret}}^{\mathrm{tail}}(i,t).

여기서

T_{\mathrm{ret}}^{\mathrm{tail}}(i,t)

은 “현재는 중요하지 않아 보여도, 미래 step에서 중요해질 가능성”을 반영한다. 이 값이 retention에서 말하는 oracle future value 또는 oracle volatility에 해당한다.

⸻

1.3 Eviction student

Teacher는 비싸므로 추론 중 직접 계산할 수 없다. 따라서 작은 student MLP를 학습한다.

\hat{s}_{\mathrm{ret}}(i,t)
=
f_{\mathrm{ret}}
\left(
\phi_{\mathrm{ret}}(i,t);
\theta_{\mathrm{ret}}
\right).

여기서

* \hat{s}_{\mathrm{ret}}(i,t): student가 예측한 retention score
* f_{\mathrm{ret}}: retention student MLP
* \phi_{\mathrm{ret}}(i,t): token i의 retention feature
* \theta_{\mathrm{ret}}: student parameter

의미는 다음과 같다.

\hat{s}_{\mathrm{ret}}(i,t) \uparrow
\quad \Rightarrow \quad
\text{KEEP 우선순위 높음}

\hat{s}_{\mathrm{ret}}(i,t) \downarrow
\quad \Rightarrow \quad
\text{DROP 가능성 높음}

⸻

1.4 Eviction feature

Retention feature는 importance와 volatility proxy 중심으로 구성한다.

\phi_{\mathrm{ret}}(i,t)
=
\left[
\hat{S}_i(t),
\operatorname{Var}_k(\hat{S}_i),
\operatorname{slope}_k(\hat{S}_i),
d_{\mathrm{frontier}}(i,t),
\operatorname{age}_i(t),
\operatorname{lastRefresh}_i,
\operatorname{pos}_i,
b
\right].

여기서 attention 기반 importance proxy는 다음과 같다.

\hat{S}_i(t)
=
\sum_{j \in Q_t}
\alpha_t(j \rightarrow i).

\alpha_t(j \rightarrow i)는 step t에서 query token j가 cache token i를 attention한 정도다.

따라서

\hat{S}_i(t)

는 현재 active query들이 token i를 얼마나 많이 읽고 있는지를 나타낸다.

최근 window k에서의 변동성은 다음처럼 쓸 수 있다.

\operatorname{Var}_k(\hat{S}_i)
=
\frac{1}{k}
\sum_{\tau=t-k+1}^{t}
\left(
\hat{S}_i(\tau)
-
\bar{S}_i
\right)^2,

\bar{S}_i
=
\frac{1}{k}
\sum_{\tau=t-k+1}^{t}
\hat{S}_i(\tau).

증가 추세는 단순히 다음처럼 근사할 수 있다.

\operatorname{slope}_k(\hat{S}_i)
=
\hat{S}_i(t)
-
\hat{S}_i(t-k+1).

또는 선형 회귀 기울기로 정의할 수도 있다.

Frontier distance는 현재 denoising frontier와 token i의 거리다.

d_{\mathrm{frontier}}(i,t)
=
\min_{m \in Q_t}
|i - m|.

cache age는 마지막으로 token i의 K/V를 계산하거나 refresh한 이후 얼마나 지났는지를 의미한다.

\operatorname{age}_i(t)
=
t
-
\operatorname{lastRefresh}_i.

중요한 설계 원칙은 다음이다.

\phi_{\mathrm{ret}}
\text{에는 drift feature를 핵심 feature로 넣지 않는다.}

이유는 eviction의 질문이

\text{이 token의 stale K/V가 얼마나 틀어졌는가?}

가 아니라,

\text{이 token 자체가 앞으로 필요한가?}

이기 때문이다.

drift가 크고 중요한 token은 drop 대상이 아니라 refresh 대상이다.

⸻

1.5 Eviction training loss

Eviction은 실제 추론에서 top-k ranking으로 동작하므로, 절대값 회귀보다 ranking loss가 자연스럽다.

Teacher target을

T_i
=
T_{\mathrm{ret}}^{\mathrm{fwd}}(i,t)

라고 쓰면, pairwise ranking loss는 다음과 같다.

\mathcal{L}_{\mathrm{ret}}(\theta_{\mathrm{ret}})
=
\sum_{\text{decision}}
\sum_{(i,k) \in \Omega_{\mathrm{ret}}}
\mathbf{1}[T_i > T_k]
\cdot
\operatorname{softplus}
\left(
-
\left(
\hat{s}_{\mathrm{ret}}(i)
-
\hat{s}_{\mathrm{ret}}(k)
\right)
\right).

여기서 \Omega_{\mathrm{ret}}는 teacher label이 관측된 token pair 집합이다.

\operatorname{softplus}(x)
=
\log(1+\exp(x)).

이 loss의 목적은 다음이다.

T_i > T_k
\quad \Rightarrow \quad
\hat{s}_{\mathrm{ret}}(i) > \hat{s}_{\mathrm{ret}}(k).

즉 teacher가 token i를 token k보다 더 keep-worthy하다고 판단하면, student도 i에 더 높은 retention score를 줘야 한다.

label gap을 반영하려면 다음처럼 margin weight를 줄 수 있다.

m_{ik}
=
\operatorname{stopgrad}
\left(
|T_i - T_k|
\right),

\mathcal{L}_{\mathrm{ret}}
=
\sum_{(i,k) \in \Omega_{\mathrm{ret}}}
m_{ik}
\cdot
\operatorname{softplus}
\left(
-
\operatorname{sign}(T_i - T_k)
\left(
\hat{s}_{\mathrm{ret}}(i)
-
\hat{s}_{\mathrm{ret}}(k)
\right)
\right).

⸻

1.6 Eviction inference

block b의 eviction 후보 집합을

\operatorname{Cand}_b
=
(\operatorname{prefix} \cup \operatorname{suffix})
\setminus
\operatorname{currentBlock}_b

라고 둔다.

각 후보 token에 대해 retention score를 계산한다.

\hat{s}_{\mathrm{ret}}(i)
=
f_{\mathrm{ret}}
\left(
\phi_{\mathrm{ret}}(i)
\right),
\quad
i \in \operatorname{Cand}_b.

retention ratio를 r라 하면 keep budget은 다음과 같다.

k_b
=
\left\lfloor
|\operatorname{Cand}_b| \cdot r
\right\rfloor.

따라서 keep set은 다음처럼 정의된다.

\operatorname{KEEP}_b
=
\operatorname{TopK}_{k_b}
\left(
\left\{
\hat{s}_{\mathrm{ret}}(i)
:
i \in \operatorname{Cand}_b
\right\}
\right).

drop set은 나머지다.

\operatorname{DROP}_b
=
\operatorname{Cand}_b
\setminus
\operatorname{KEEP}_b.

volatility 보호 장치를 넣는다면 다음처럼 쓴다.

\operatorname{Protect}_b
=
\left\{
i \in \operatorname{Cand}_b
:
\operatorname{volProxy}(i,t) > \tau_{\mathrm{vol}}
\right\}.

그러면 keep set은

\operatorname{KEEP}_b
=
\operatorname{Protect}_b
\cup
\operatorname{TopK}_{k_b - |\operatorname{Protect}_b|}
\left(
\operatorname{Cand}_b
\setminus
\operatorname{Protect}_b;
\hat{s}_{\mathrm{ret}}
\right)

로 정의할 수 있다.

마지막으로 K/V cache를 keep index 기준으로 gather한다.

K \leftarrow \operatorname{Gather}(K, \operatorname{KEEP}_b),

V \leftarrow \operatorname{Gather}(V, \operatorname{KEEP}_b).

⸻

2. Student 2: Refresh

Refresh의 질문은 다음과 같다.

\text{살아남은 token } i \text{의 stale K/V를 지금 fresh K/V로 바꿀 가치가 있는가?}

즉 refresh는 token의 신선도 가치를 판단한다.

⸻

2.1 Refresh teacher target

Refresh teacher는 같은 step t에서 stale K/V를 reuse했을 때와 fresh K/V로 refresh했을 때의 loss 차이를 본다.

T_{\mathrm{ref}}(i,t)
=
L_t(\operatorname{REUSE}_i)
-
L_t(\operatorname{REFRESH}_i).

부호 해석은 다음과 같다.

T_{\mathrm{ref}}(i,t) > 0
\quad \Rightarrow \quad
\operatorname{REFRESH} \text{ 이득 있음}

T_{\mathrm{ref}}(i,t) = 0
\quad \Rightarrow \quad
\operatorname{REFRESH} \text{ 효과 없음}

T_{\mathrm{ref}}(i,t) < 0
\quad \Rightarrow \quad
\operatorname{REFRESH} \text{가 해로움}

즉 refresh target은 단순 ranking target이 아니라 signed target이다.

⸻

2.2 Cache representation과 drift

token i의 cache representation을

c_i
=
(K_i, V_i)

라고 하자.

layer까지 포함하면

c_i
=
\left\{
K_{\ell,i},
V_{\ell,i}
\right\}_{\ell=1}^{L_{\mathrm{layer}}}.

현재 context 기준으로 재계산한 fresh cache는

c_i^{\mathrm{fresh}},

과거 context 기준으로 저장된 stale cache는

c_i^{\mathrm{stale}}

라고 둔다.

cache drift는 둘의 차이다.

\Delta c_i
=
c_i^{\mathrm{fresh}}
-
c_i^{\mathrm{stale}}.

drift norm은 다음과 같이 정의할 수 있다.

D_i(t)
=
\left\|
c_i^{\mathrm{fresh}}
-
c_i^{\mathrm{stale}}
\right\|_2.

K와 V를 분리하면 다음과 같다.

D_i^{K}(t)
=
\left\|
K_i^{\mathrm{fresh}}
-
K_i^{\mathrm{stale}}
\right\|_2,

D_i^{V}(t)
=
\left\|
V_i^{\mathrm{fresh}}
-
V_i^{\mathrm{stale}}
\right\|_2.

layer-wise로 쓰면

D_i^{K}(t)
=
\sum_{\ell=1}^{L_{\mathrm{layer}}}
\left\|
K_{\ell,i}^{\mathrm{fresh}}
-
K_{\ell,i}^{\mathrm{stale}}
\right\|_2,

D_i^{V}(t)
=
\sum_{\ell=1}^{L_{\mathrm{layer}}}
\left\|
V_{\ell,i}^{\mathrm{fresh}}
-
V_{\ell,i}^{\mathrm{stale}}
\right\|_2.

relative drift를 쓰면 scale 차이를 줄일 수 있다.

\widetilde{D}_i^{K}(t)
=
\frac{
\left\|
K_i^{\mathrm{fresh}}
-
K_i^{\mathrm{stale}}
\right\|_2
}{
\left\|
K_i^{\mathrm{fresh}}
\right\|_2
+
\varepsilon
},

\widetilde{D}_i^{V}(t)
=
\frac{
\left\|
V_i^{\mathrm{fresh}}
-
V_i^{\mathrm{stale}}
\right\|_2
}{
\left\|
V_i^{\mathrm{fresh}}
\right\|_2
+
\varepsilon
}.

⸻

2.3 K-drift와 V-drift의 의미

Attention score는 보통 다음과 같다.

a_{j,i}
=
\frac{
Q_j^\top K_i
}{
\sqrt{d}
}.

따라서 K_i가 바뀌면 query j가 token i를 얼마나 볼지가 바뀐다.

즉

D_i^K(t) \uparrow
\quad \Rightarrow \quad
\text{attention routing이 바뀔 가능성 증가}

이다.

반면 attention output은 단순화하면 다음과 같다.

o_j
=
\sum_i
\alpha(j,i) V_i.

따라서 V_i가 바뀌면 token i가 읽혔을 때 전달되는 content 자체가 바뀐다.

즉

D_i^V(t) \uparrow
\quad \Rightarrow \quad
\text{읽히는 content가 stale할 가능성 증가}

이다.

요약하면 다음과 같다.

K\text{-drift}
\quad \approx \quad
\text{routing drift}

V\text{-drift}
\quad \approx \quad
\text{content drift}

⸻

2.4 Sensitivity

drift가 크다고 항상 refresh해야 하는 것은 아니다. 그 token을 아무도 읽지 않으면 output에 영향이 작기 때문이다.

따라서 sensitivity를 정의한다.

\operatorname{Sens}_i(t)
=
\left\|
\nabla_{c_i}
L_t
\right\|_2.

이는 token i의 cache representation이 조금 바뀔 때 loss가 얼마나 민감하게 반응하는지를 의미한다.

\operatorname{Sens}_i(t) \uparrow
\quad \Rightarrow \quad
c_i \text{의 변화가 output loss에 큰 영향}

\operatorname{Sens}_i(t) \downarrow
\quad \Rightarrow \quad
c_i \text{가 변해도 output loss에 작은 영향}

하지만 \nabla_{c_i}L_t를 추론 중 매번 계산하는 것은 비싸다. 따라서 attention 기반 proxy를 사용한다.

\hat{S}_i(t)
=
\sum_{j \in Q_t}
\alpha_t(j \rightarrow i).

즉

\hat{S}_i(t)
\approx
\operatorname{Sens}_i(t)

로 사용한다.

정확히 말하면

\hat{S}_i(t)

는 true gradient sensitivity가 아니라 reader-sensitivity proxy다.

⸻

2.5 Refresh value의 Taylor approximation

Refresh teacher는 다음과 같다.

T_{\mathrm{ref}}(i,t)
=
L_t(c_i^{\mathrm{stale}})
-
L_t(c_i^{\mathrm{fresh}}).

fresh cache를 stale cache 기준으로 쓰면

c_i^{\mathrm{fresh}}
=
c_i^{\mathrm{stale}}
+
\Delta c_i.

1차 Taylor approximation을 적용하면

L_t(c_i^{\mathrm{fresh}})
\approx
L_t(c_i^{\mathrm{stale}})
+
\left\langle
\nabla_{c_i}L_t,
\Delta c_i
\right\rangle.

따라서

T_{\mathrm{ref}}(i,t)
=
L_t(c_i^{\mathrm{stale}})
-
L_t(c_i^{\mathrm{fresh}})

\approx
L_t(c_i^{\mathrm{stale}})
-
\left[
L_t(c_i^{\mathrm{stale}})
+
\left\langle
\nabla_{c_i}L_t,
\Delta c_i
\right\rangle
\right].

정리하면

T_{\mathrm{ref}}(i,t)
\approx
-
\left\langle
\nabla_{c_i}L_t,
\Delta c_i
\right\rangle.

이 식이 중요한 이유는 refresh value가 단순히 drift magnitude가 아니라는 점을 보여주기 때문이다.

D_i(t)
=
\|\Delta c_i\|_2

가 커도, 그 방향이 loss를 줄이는 방향이 아니면 refresh가 도움이 되지 않는다.

⸻

2.6 Sensitivity × Drift bound

Cauchy-Schwarz inequality에 의해

\left|
\left\langle
a,b
\right\rangle
\right|
\le
\|a\|_2 \|b\|_2.

여기서

a = \nabla_{c_i}L_t,
\quad
b = \Delta c_i

로 두면

\left|
T_{\mathrm{ref}}(i,t)
\right|
\approx
\left|
-
\left\langle
\nabla_{c_i}L_t,
\Delta c_i
\right\rangle
\right|

=
\left|
\left\langle
\nabla_{c_i}L_t,
\Delta c_i
\right\rangle
\right|

\le
\left\|
\nabla_{c_i}L_t
\right\|_2
\cdot
\left\|
\Delta c_i
\right\|_2.

따라서

\left|
T_{\mathrm{ref}}(i,t)
\right|
\le
\operatorname{Sens}_i(t)
\cdot
D_i(t).

즉 refresh gain의 크기는 sensitivity와 drift의 곱으로 upper-bound된다.

\text{refresh value}
\approx
\text{signed alignment of sensitivity and drift}.

⸻

2.7 Changed-context exposure

실제 drift

D_i(t)
=
\left\|
c_i^{\mathrm{fresh}}
-
c_i^{\mathrm{stale}}
\right\|_2

를 매 step 계산하려면 결국 fresh K/V를 계산해야 한다. 그러면 refresh 비용을 아끼려는 목적과 충돌한다.

따라서 drift proxy로 changed-context exposure를 사용한다.

\hat{E}_i(t)
\approx
D_i(t).

가장 단순한 정의는 다음과 같다.

\hat{E}_i(t)
=
\sum_{u=\operatorname{lastRefresh}_i+1}^{t}
\operatorname{exposure}_i(u).

step u에서 새로 unmask된 token 집합을 M_u라고 하면, 위치 기반 exposure는 다음처럼 정의할 수 있다.

\operatorname{exposure}_i(u)
=
\sum_{m \in M_u}
\exp
\left(
-\frac{|i-m|}{\lambda}
\right).

따라서

\hat{E}_i(t)
=
\sum_{u=\operatorname{lastRefresh}_i+1}^{t}
\sum_{m \in M_u}
\exp
\left(
-\frac{|i-m|}{\lambda}
\right).

attention 기반 exposure도 가능하다.

\operatorname{exposure}_i(u)
=
\sum_{m \in M_u}
\alpha_u(i \rightarrow m)

또는

\operatorname{exposure}_i(u)
=
\sum_{m \in M_u}
\alpha_u(m \rightarrow i).

의미는 다음과 같다.

\hat{E}_i(t) \uparrow
\quad \Rightarrow \quad
\text{마지막 refresh 이후 token } i \text{ 주변 context가 많이 바뀜}

따라서 stale K/V와 fresh K/V 사이의 drift가 클 가능성이 높다.

⸻

2.8 Refresh student

Refresh student는 다음과 같이 정의한다.

\hat{s}_{\mathrm{ref}}(i,t)
=
f_{\mathrm{ref}}
\left(
\phi_{\mathrm{ref}}(i,t);
\theta_{\mathrm{ref}}
\right).

feature는 drift proxy와 sensitivity proxy 중심이다.

\phi_{\mathrm{ref}}(i,t)
=
\left[
\hat{E}_i(t),
\hat{S}_i(t),
\hat{s}_{\mathrm{prev}}(i,t),
\operatorname{age}_i(t),
\operatorname{lastRefresh}_i,
\operatorname{pos}_i,
t
\right].

여기서

\hat{E}_i(t)

는 changed-context exposure, 즉 drift proxy이고,

\hat{S}_i(t)

는 lagged attention, 즉 sensitivity proxy다.

핵심 구조는 다음과 같다.

\hat{s}_{\mathrm{ref}}(i,t)
\approx
\text{signed refresh gain}.

즉

\hat{s}_{\mathrm{ref}}(i,t) > 0
\quad \Rightarrow \quad
\text{refresh가 유리할 가능성}

\hat{s}_{\mathrm{ref}}(i,t) \le 0
\quad \Rightarrow \quad
\text{reuse가 유리하거나 refresh 불필요}

⸻

2.9 Refresh training loss

Refresh는 ranking과 sign preservation이 모두 필요하다.

Teacher target은

T_i
=
T_{\mathrm{ref}}(i,t)

이다.

Ranking loss는 다음처럼 쓸 수 있다.

\mathcal{L}_{\mathrm{ref}}^{\mathrm{rank}}
=
\sum_{(i,k) \in \Omega_{\mathrm{ref}}}
\operatorname{softplus}
\left(
-
\operatorname{sign}(T_i - T_k)
\left(
\hat{s}_{\mathrm{ref}}(i)
-
\hat{s}_{\mathrm{ref}}(k)
\right)
\right).

Signed regression auxiliary는 다음과 같다.

\mathcal{L}_{\mathrm{ref}}^{\mathrm{reg}}
=
\sum_{(i,t) \in \Omega_{\mathrm{ref}}}
\rho
\left(
\hat{s}_{\mathrm{ref}}(i,t)
-
T_{\mathrm{ref}}(i,t)
\right).

여기서 \rho는 L2 loss, Huber loss, 또는 clipped regression loss를 사용할 수 있다.

Sign classification loss는 다음처럼 둘 수 있다.

y_i(t)
=
\mathbf{1}
\left[
T_{\mathrm{ref}}(i,t) > 0
\right].

\mathcal{L}_{\mathrm{ref}}^{\mathrm{sign}}
=
\operatorname{BCE}
\left(
\sigma
\left(
\frac{\hat{s}_{\mathrm{ref}}(i,t)}{\gamma}
\right),
y_i(t)
\right).

전체 refresh loss는

\mathcal{L}_{\mathrm{ref}}
=
\mathcal{L}_{\mathrm{ref}}^{\mathrm{rank}}
+
\lambda_{\mathrm{reg}}
\mathcal{L}_{\mathrm{ref}}^{\mathrm{reg}}
+
\lambda_{\mathrm{sign}}
\mathcal{L}_{\mathrm{ref}}^{\mathrm{sign}}.

목표는 다음이다.

T_{\mathrm{ref}}(i,t) > T_{\mathrm{ref}}(k,t)
\quad \Rightarrow \quad
\hat{s}_{\mathrm{ref}}(i,t)
>
\hat{s}_{\mathrm{ref}}(k,t)

그리고 동시에

T_{\mathrm{ref}}(i,t) > 0
\quad \Rightarrow \quad
\hat{s}_{\mathrm{ref}}(i,t) > 0

T_{\mathrm{ref}}(i,t) < 0
\quad \Rightarrow \quad
\hat{s}_{\mathrm{ref}}(i,t) < 0.

⸻

2.10 Refresh inference

Refresh는 eviction에서 살아남은 token에 대해서만 수행한다.

i \in \operatorname{KEEP}_b.

각 kept token에 대해 score를 계산한다.

\hat{s}_{\mathrm{ref}}(i,t)
=
f_{\mathrm{ref}}
\left(
\phi_{\mathrm{ref}}(i,t)
\right).

refresh 후보는 threshold를 통과한 token이다.

\operatorname{Eligible}_{\mathrm{ref}}(t)
=
\left\{
i \in \operatorname{KEEP}_b
:
\hat{s}_{\mathrm{ref}}(i,t) > \tau_{\mathrm{ref}}
\right\}.

budget을 B_t라고 하면 refresh set은 다음과 같다.

\operatorname{REFRESH}_t
=
\operatorname{TopK}_{B_t}
\left(
\operatorname{Eligible}_{\mathrm{ref}}(t);
\hat{s}_{\mathrm{ref}}
\right).

reuse set은 나머지다.

\operatorname{REUSE}_t
=
\operatorname{KEEP}_b
\setminus
\operatorname{REFRESH}_t.

중요한 점은 추론 시에는 oracle T_{\mathrm{ref}}를 모른다는 것이다. 따라서 추론 rule은 다음처럼 써야 한다.

\hat{s}_{\mathrm{ref}}(i,t) \le \tau_{\mathrm{ref}}
\quad \Rightarrow \quad
\text{do not refresh}.

즉 추론에서는

T_{\mathrm{ref}}(i,t) < 0

이라는 조건을 직접 사용할 수 없다.

⸻

3. 통합 추론 루프

전체 시스템은 다음 순서로 동작한다.

3.1 Prefill

C_0
=
\operatorname{PrefillKV}(x_{\mathrm{prompt}}).

cache metadata를 초기화한다.

\operatorname{age}_i(0) = 0,
\quad
\hat{E}_i(0) = 0,
\quad
\operatorname{lastRefresh}_i = 0.

⸻

3.2 Block boundary eviction

block b 시작 시 후보 집합을 만든다.

\operatorname{Cand}_b
=
(\operatorname{prefix} \cup \operatorname{suffix})
\setminus
\operatorname{currentBlock}_b.

Retention score를 계산한다.

\hat{s}_{\mathrm{ret}}(i)
=
f_{\mathrm{ret}}
\left(
\phi_{\mathrm{ret}}(i)
\right),
\quad
i \in \operatorname{Cand}_b.

Keep budget:

k_b
=
\left\lfloor
|\operatorname{Cand}_b| r
\right\rfloor.

Keep/drop decision:

\operatorname{KEEP}_b
=
\operatorname{TopK}_{k_b}
\left(
\operatorname{Cand}_b;
\hat{s}_{\mathrm{ret}}
\right),

\operatorname{DROP}_b
=
\operatorname{Cand}_b
\setminus
\operatorname{KEEP}_b.

Cache compaction:

K \leftarrow \operatorname{Gather}(K,\operatorname{KEEP}_b),
\quad
V \leftarrow \operatorname{Gather}(V,\operatorname{KEEP}_b).

⸻

3.3 Step-wise refresh

block 내부 step t마다 kept token에 대해서만 refresh score를 계산한다.

\hat{s}_{\mathrm{ref}}(i,t)
=
f_{\mathrm{ref}}
\left(
\phi_{\mathrm{ref}}(i,t)
\right),
\quad
i \in \operatorname{KEEP}_b.

Refresh 후보:

\operatorname{Eligible}_{\mathrm{ref}}(t)
=
\left\{
i \in \operatorname{KEEP}_b
:
\hat{s}_{\mathrm{ref}}(i,t) > \tau_{\mathrm{ref}}
\right\}.

Refresh set:

\operatorname{REFRESH}_t
=
\operatorname{TopK}_{B_t}
\left(
\operatorname{Eligible}_{\mathrm{ref}}(t);
\hat{s}_{\mathrm{ref}}
\right).

Reuse set:

\operatorname{REUSE}_t
=
\operatorname{KEEP}_b
\setminus
\operatorname{REFRESH}_t.

Partial forward는 다음 상태로 수행한다.

\operatorname{PartialForward}
\left(
\operatorname{activeFresh}
+
\operatorname{REFRESH}_t
+
\operatorname{REUSE}_t
\right).

그 결과로 active query를 예측하고 mask를 해제한다.

x_{t+1}
=
\operatorname{Unmask}
\left(
x_t,
Q_t,
p_\theta(\cdot \mid x_t, C_t)
\right).

⸻

3.4 Bookkeeping update

refresh된 token은 exposure와 age를 reset한다.

i \in \operatorname{REFRESH}_t
\quad \Rightarrow \quad
\operatorname{age}_i(t+1)=0,

i \in \operatorname{REFRESH}_t
\quad \Rightarrow \quad
\hat{E}_i(t+1)=0,

i \in \operatorname{REFRESH}_t
\quad \Rightarrow \quad
\operatorname{lastRefresh}_i=t.

reuse된 token은 age와 exposure를 누적한다.

i \in \operatorname{REUSE}_t
\quad \Rightarrow \quad
\operatorname{age}_i(t+1)
=
\operatorname{age}_i(t)+1.

i \in \operatorname{REUSE}_t
\quad \Rightarrow \quad
\hat{E}_i(t+1)
=
\hat{E}_i(t)
+
\operatorname{exposure}_i(t).

⸻

4. Offline label generation

dense rollout에서 pseudo-target을 먼저 수집한다.

\hat{x}^{\mathrm{dense}}_{t,j}
=
\arg\max_x
p_\theta^{\mathrm{dense}}
\left(
x
\mid
x_t
\right).

그리고 mixed-cache trace를 수집한다.

\tau
=
\left\{
C_t,
Q_t,
x_t,
\hat{x}^{\mathrm{dense}}_{t,j},
\operatorname{age}_i(t),
\hat{E}_i(t),
\hat{S}_i(t)
\right\}_{t=1}^{T}.

Retention label은 sampled (i,t)에서 intervention만 바꿔 계산한다.

T_{\mathrm{ret}}^{\mathrm{fwd}}(i,t)
=
\sum_{u=t}^{H_i}
\left[
L_u(\operatorname{DROP}_i)
-
L_u(\operatorname{KEEP}_i)
\right].

Refresh label은 kept token에 대해 계산한다.

T_{\mathrm{ref}}(i,t)
=
L_t(\operatorname{REUSE}_i)
-
L_t(\operatorname{REFRESH}_i).

모든 token과 모든 step에 대해 label을 만들면 너무 비싸므로, observed subset만 사용한다.

\Omega_{\mathrm{ret}}
\subset
\{(i,k,t)\},

\Omega_{\mathrm{ref}}
\subset
\{(i,t)\}.

loss는 observed subset에 대해서만 계산한다.

⸻

5. 핵심 요약

Eviction은 다음 value를 학습한다.

T_{\mathrm{ret}}^{\mathrm{fwd}}(i,t)
=
\sum_{u=t}^{H_i}
\left[
L_u(\operatorname{DROP}_i)
-
L_u(\operatorname{KEEP}_i)
\right].

이는 token i를 drop했을 때의 미래 누적 손해다.

T_{\mathrm{ret}}^{\mathrm{fwd}} > 0
\quad \Rightarrow \quad
\operatorname{KEEP}

T_{\mathrm{ret}}^{\mathrm{fwd}} \le 0
\quad \Rightarrow \quad
\operatorname{DROP}

Refresh는 다음 value를 학습한다.

T_{\mathrm{ref}}(i,t)
=
L_t(\operatorname{REUSE}_i)
-
L_t(\operatorname{REFRESH}_i).

이는 stale K/V를 reuse하는 것보다 fresh K/V로 refresh했을 때 얻는 signed gain이다.

T_{\mathrm{ref}} > 0
\quad \Rightarrow \quad
\operatorname{REFRESH}

T_{\mathrm{ref}} \le 0
\quad \Rightarrow \quad
\operatorname{REUSE}

Refresh value는 다음처럼 근사된다.

T_{\mathrm{ref}}(i,t)
\approx
-
\left\langle
\nabla_{c_i}L_t,
c_i^{\mathrm{fresh}}
-
c_i^{\mathrm{stale}}
\right\rangle.

그리고 그 크기는 다음으로 bound된다.

\left|
T_{\mathrm{ref}}(i,t)
\right|
\le
\underbrace{
\left\|
\nabla_{c_i}L_t
\right\|_2
}_{\text{sensitivity}}
\cdot
\underbrace{
\left\|
c_i^{\mathrm{fresh}}
-
c_i^{\mathrm{stale}}
\right\|_2
}_{\text{drift}}.

따라서 전체 설계는 다음 한 줄로 정리된다.

\boxed{
\text{Eviction}
=
\text{importance}
+
\text{future volatility}
}

\boxed{
\text{Refresh}
=
\text{signed}
\left(
\text{sensitivity}
\times
\text{drift}
\right)
}

추론 순서는 반드시 다음과 같다.

\boxed{
\operatorname{Eviction}
\rightarrow
\operatorname{Refresh}
}

왜냐하면

\operatorname{DROP}_b
\cap
\operatorname{REFRESH}_t
=
\varnothing

이고, DROP된 token은 더 이상 cache에 존재하지 않으므로 refresh할 수 없기 때문이다.

핵심만 더 줄이면, 문서 본문에는 아래 두 식을 중심으로 두면 됩니다.

T_{\mathrm{ret}}^{\mathrm{fwd}}(i,t)
=
\sum_{u=t}^{H_i}
\left[
L_u(\operatorname{DROP}_i)
-
L_u(\operatorname{KEEP}_i)
\right]

T_{\mathrm{ref}}(i,t)
=
L_t(\operatorname{REUSE}_i)
-
L_t(\operatorname{REFRESH}_i)
\approx
-
\left\langle
\nabla_{c_i}L_t,
c_i^{\mathrm{fresh}}-c_i^{\mathrm{stale}}
\right\rangle

첫 번째는 버렸을 때의 미래 누적 손해, 두 번째는 새로 계산했을 때의 현재 signed 이득입니다.