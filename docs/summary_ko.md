# 연구 해설서: 측정 언래블링 게이지 제어 및 앙상블-궤적 양자 음펨바 역전 현상

## 1. 연구 동기와 핵심 질문

고전 열역학에서 뜨거운 물이 차가운 물보다 더 빨리 어는 **음펨바 효과(Mpemba effect)**는 최근 열린 양자계(open quantum systems)로 확장되어 양자 상태 준비 가속, 대칭성 복원(entanglement asymmetry restoration), 양자 배터리 충전 등 다양한 분야에서 핵심 주제로 연구되고 있습니다.

기존의 모든 마르코프 열린 양자계 음펨바 연구는 린드블라드(GKSL) 마스터 방정식

$$
\frac{d\rho}{dt} = \mathcal{L}[\rho] = -i[H, \rho] + \sum_{\mu=1}^M \left(L_\mu \rho L_\mu^\dagger - \frac{1}{2}\{L_\mu^\dagger L_\mu, \rho\}\right)
$$

의 리우빌리안 고유모드 스펙트럼만을 기준으로 이완 속도와 음펨바 교차 여부를 판정해 왔습니다. 본 연구는 지금까지 제기되지 않았던 다음의 근본적인 물리적 질문을 던집니다.

> **"시스템의 해밀토니안 $H$와 열욕조 결합 $L_\mu$에 어떠한 피드백이나 변경도 가하지 않고, 오직 방출된 복사를 원거리에서 검출하는 수동적 측정 방식(언래블링 게이지: 광자 계수 vs. 호모다인 간섭 측정)만 바꿀 때, 단일 실험 시행(양자 궤적) 수준에서의 양자 음펨바 효과는 불변하는가, 아니면 소멸·역전·창발될 수 있는가?"**

---

## 2. 주요 이론적 발견 및 수학적 정리 요약

### 정리 1: 부분 관측 언래블링 게이지 불변성과 암흑상태 흡수 고정점 보조정리

검출 효율 $\eta \in [0, 1]$, 선형 광학 유니터리 혼합 $U \in U(M)$, 국소 발진기 복소 변위 $\boldsymbol{\alpha} \in \mathbb{C}^M$에 대하여 관측 채널 $M_\mu = \sqrt{\eta}\sum_\nu U_{\mu\nu}L_\nu + \alpha_\mu I$, 비관측 채널 $N_\nu = \sqrt{1-\eta}L_\nu$, 게이지 해밀토니안 $\tilde{H} = H + \frac{\sqrt{\eta}}{2i}\sum_\mu (\alpha_\mu^* \sum_\nu U_{\mu\nu}L_\nu - \text{H.c.})$를 도입하면 전체 마스터 방정식 $\mathcal{L}[\rho]$는 **항등적으로 불변**입니다. 따라서 앙상블 밀도행렬 $\rho(t) = \mathbb{E}[\rho_c(t)]$와 앙상블 음펨바 교차 시간 $t_M^{\mathrm{ens}}$는 완벽한 게이지 불변량입니다.

반면 $\eta = 1$에서의 유효 비에르미트 해밀토니안은

$$
\tilde{H}_{\mathrm{eff}}(\boldsymbol{\beta}) = H - \frac{i}{2}\sum_\nu L_\nu^\dagger L_\nu - i\sum_\nu \beta_\nu^* L_\nu - \frac{i}{2}\|\boldsymbol{\beta}\|^2 I \quad (\boldsymbol{\beta} = U^\dagger \boldsymbol{\alpha})
$$

가 되어 생성 연산자 $L_\nu^\dagger$ 항이 정확히 상쇄됩니다. 그 결과 순수 암흑 정상상태 $|0\rangle$($H|0\rangle = L_\nu|0\rangle = 0$)는 **모든 게이지 $(U, \boldsymbol{\alpha})$에서 모든 개별 양자 궤적의 엄밀한 흡수 고정점**으로 유지되면서도, $|0\rangle$로 수렴하는 확률적 경로의 기하학(불연속 포아송 점프 vs. 연속 위너 확산)이 $(U, \boldsymbol{\alpha})$에 의해 근본적으로 재편됩니다.

### 정리 2: 4-영역 음펨바 상도표 및 후방 콜모고로프 단조성에 의한 도달 시간 역전 증명

자발 방출 큐비트($L = \sqrt{\gamma}\sigma_-$)에서 초기 순수 상태 $|\psi(\theta_0, \phi_0)\rangle = \cos(\theta_0/2)|0\rangle + e^{i\phi_0}\sin(\theta_0/2)|1\rangle$($0 < \theta_B < \theta_A \le \pi$)를 비교하면 다음이 성립합니다.

1. **무조건부 앙상블 엄밀 해**: $\theta_A + \theta_B > \pi$일 때 그리고 그때에만 앙상블 음펨바 교차가 발생하며, 정확한 교차 시각은
   $$
   \gamma t_M^{\mathrm{ens}}(\theta_A, \theta_B) = \ln\!\left(\frac{\sin^2(\theta_A/2) + \sin^2(\theta_B/2)}{\sin^2(\theta_A/2) + \sin^2(\theta_B/2) - 1}\right)
   $$
   입니다. 특히 $|1\rangle$($\theta_A = \pi$) 대 $|+\rangle$($\theta_B = \pi/2$)의 경우 $\gamma t_M^{\mathrm{ens}} = \ln 3 \approx 1.0986$입니다.
2. **직접 광자 계수($\alpha = 0$)**: 목표 추적 거리 $\varepsilon$에 도달하는 평균 최초 도달 시간(MFPT)은 닫힌 공식
   $$
   \gamma\langle\tau_\varepsilon\rangle(\theta_0; 0) = \cos^2(\theta_0/2)\ln\!\left(\frac{\tan^2(\theta_0/2)(1-\varepsilon^2)}{\varepsilon^2}\right) + \frac{\sin^2(\theta_0/2) - \varepsilon^2}{1 - \varepsilon^2}
   $$
   로 주어지며, $\varepsilon = 0.10$에서 $\gamma\langle\tau_\varepsilon\rangle_{|1\rangle}(0) = 1.0000 < \gamma\langle\tau_\varepsilon\rangle_{|+\rangle}(0) = 2.7925$로서 멀리 있던 $|1\rangle$이 2.79배 빠르게 도달합니다.
3. **호모다인 확산 극한($|\alpha| \to \infty, \varphi = 0$)에서의 완전 역전(Regime III)**: 파울리 기저 $\sigma_z \equiv |1\rangle\langle 1| - |0\rangle\langle 0|$에서 $xz$-자오선($y_c = 0$)이 정확히 불변 다양체를 이루며, 여기 상태 점유율 $p_1(t) = D_c(t)^2$는 1차원 자율 이토 확률미분방정식
   $$
   dp_1 = -\gamma p_1\,dt - 2\sqrt{\gamma}\,p_1^{3/2}\sqrt{1 - p_1}\,dW_t
   $$
   를 따릅니다. $p = 1$은 블로흐 대원의 북극 통과를 접어 놓은 반사 정칙 경계(reflecting regular boundary)이며 $1/2$-횔더 확산 계수에 대한 Yamada–Watanabe 유일성 정리 및 비교 정리에 의해 경로 순서가 역전 없이 보존됩니다. 후방 콜모고로프 미분방정식을 적분인자 $\mu(p) = \sqrt{(1-p)/p}\,e^{1/(2p)}$로 적분하면 모든 $p \in (0, 1]$에서
   $$
   T'(p) = \frac{1}{\gamma}\int_0^1 \big[1 + (p^{-1}-1)w^2\big]^2 \exp\!\left[-\frac{1}{2}(p^{-1}-1)(1-w^2)\right] dw > 0
   $$
   임이 엄밀히 증명됩니다. 따라서 $\varepsilon$ 값과 무관한 보편 상수만큼 $|1\rangle$이 $|+\rangle$보다 **항상 더 늦게 도달**합니다:
   $$
   \gamma\Big(\langle\tau_\varepsilon\rangle_{|1\rangle}(\infty) - \langle\tau_\varepsilon\rangle_{|+\rangle}(\infty)\Big) = \gamma\int_{1/2}^1 T'(p)\,dp = 0.5781496676\dots > 0.
   $$
4. **게이지 유도 궤적 전용 음펨바 창발(Regime IV)**: $\theta_A + \theta_B \le \pi$ 영역에서는 앙상블 음펨바 효과가 수학적으로 불가능하지만, 유한한 국소 발진기 진폭($|\alpha| \approx 0.75\sqrt{\gamma}$)에서 점프 연산자 $\tilde{L}_\alpha = \sqrt{\gamma}\sigma_- + \alpha I$의 위상 보강·상쇄 간섭을 이용하면 단일 궤적 추적 거리와 평균 도달 시간 모두에서 음펨바 추월이 창발합니다.

### 정리 3 및 다체·실험 검증: $N$-스핀 XXZ 사슬과 초전도 회로 QED 임계 효율 $\eta_c$

- **상호작용 다체 XXZ 스핀 사슬($N = 4, 6, 8$)**: 기울어진 강자성 초기 상태의 부분계 얽힘 비대칭성 $\Delta S_Q$를 분석한 결과, 광자 계수($\alpha = 0$)는 매 점프마다 확정된 $U(1)$ 전하 섹터로 상태를 투영하여 다체 궤적 음펨바 교차를 유지하는 반면, 호모다인 측정($|\alpha| \to \infty$)은 전하 섹터 간 양자 결맞음을 지속 주입하여 모든 계 크기 $N = 4, 6, 8$에서 궤적 음펨바 교차를 소멸시킵니다.
- **불완전 검출 효율 $\eta \in [0, 1]$**: 현실 실험의 부분 관측 확률적 마스터 방정식을 시뮬레이션한 결과, 임계 검출 효율이 **$\eta_c \approx 0.38$**로 도출되었습니다. 초기 초전도 궤적 실험(Murch *et al.*, $\eta \approx 0.49$)부터 현대 초전도 트랜스몬-공진기 회로 QED의 조셉슨 파라메트릭 증폭기(JPA/TWPA) 검출 효율($\eta \approx 0.50 \sim 0.80$)까지 모두 $\eta_c$를 크게 상회하므로, 추가 하드웨어 변경 없이 즉시 실험적 검증이 가능합니다.
