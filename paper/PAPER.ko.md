# 저등급 AI 모델의 반복 반추는 언제 성능을 높이는가?
### 형식적 수렴 한계, 검증 게이트 단조 반추(RumiGate), 그리고 비용-품질 파레토 스케일링

> **영문 원문 (LaTeX / PDF)**: [`paper/main.tex`](main.tex) · [`paper/rumigate_paper.pdf`](rumigate_paper.pdf)  
> **재현 코드 및 실사용 도구**: https://github.com/toddsky04-alt/RumiGate

---

## 초록 (Abstract)

실무 AI 시스템에서 가장 자주 제기되는 질문 중 하나는 **"비용이 10~20배 저렴한 저등급 AI 모델(예: `gemini-3.8-flash`, `gpt-5-mini`, `claude-haiku-4-5`, 로컬 3B~8B 모델)이라도 같은 문제에 대해 계속 반추(Iterative Rumination)시키면 상위 프런티어 모델에 필적하는 결과를 얻을 수 있는가?"**이다. 기존 선행 연구들은 겉보기에 상반된 결론을 제시해 왔다. 외부 피드백 없는 단순 자기성찰(Blind Self-Correction)은 오히려 정확도를 떨어뜨리는 반면(Huang et al., ICLR 2024; Kumar et al., 2024), 테스트 타임 컴퓨트와 검증기를 결합한 접근은 모델 크기 확대보다 더 큰 효율을 보이기도 한다(Snell et al., 2024; Zhang et al., 2024).

본 논문은 다중 라운드 반추를 **게이트가 결합된 2-상태 마르코프 연쇄(Gated Two-State Markov Chain)**로 형식화하여 이 역설을 수학적·실증적으로 해명하고, 이를 즉시 실무에 투입할 수 있는 오픈소스 프레임워크 **RumiGate**를 구현·배포한다. 본 연구의 핵심 정리 3가지는 다음과 같다:

1. **정리 1 (맹목적 반추 붕괴 조건)**: 외부 검증 없이 저등급 모델에 단순히 "다시 생각해 보라"고 반복 요청하면, 아첨적 자기 의심(sycophantic self-doubt)으로 인해 정답을 오답으로 망가뜨리는 오염률 $\beta$가 오답 복구율 $\alpha$를 압도($\beta > \alpha \frac{1-p_0}{p_0}$)하며 정확도가 라운드가 늘수록 **단조 하락**한다.
2. **정리 2 (검증기 정밀도 상전이 경계)**: 단조 검증 게이트(Monotonic Verification Gate) 하에서 반추가 단일 패스 대비 엄격히 이득이 되는 필요충분조건은 검증기의 진양성 재현율 $\tau_{\mathrm{tp}}$와 위양성 허용률 $\varepsilon_{\mathrm{fp}}$가 $\frac{\tau_{\mathrm{tp}}}{\varepsilon_{\mathrm{fp}}} > \frac{p_0}{1-p_0}\frac{\beta}{\alpha}$를 만족할 때이다. 특히 AST/단위테스트·JSON 스키마·정규식 같은 **건전한 결정론적 검증기($\varepsilon_{\mathrm{fp}} = 0$)**에서는 정답 오염률이 $\beta_{\mathrm{eff}} = 0$이 되어 정확도가 $p_K = 1 - (1-p_0)\prod_{t=1}^{K-1}(1-\alpha_t\tau_{\mathrm{tp}})$로 **단조 증가**한다.
3. **정리 3 (비용-품질 파레토 우위)**: 조기 종료(Early-Exit)와 선형 $O(K)$ 델타 메모리(Delta-Memory)를 결합하면 기대 라운드 수 $\mathbb{E}[T]$가 프런티어-저등급 가격비 $r \in [10, 20]$보다 훨씬 작아져, **하이브리드 캐스케이드(저등급 RumiGate + 미해결 테일만 상위 모델 에스컬레이션)**가 순수 프런티어 단일 패스보다 **더 높은 정확도와 최대 9.0배 낮은 비용**을 동시에 달성한다.

---

## 1. 서론 및 연구 질문

본 연구는 다음 두 가지 질문에 정량적으로 답한다:
- **RQ1**: 저등급 AI 모델에 동일한 과제를 반복 반추시킬 때, 정확도는 실제로 상승하는가 아니면 하락하는가?
- **RQ2**: 만약 조건부로 성능이 상승한다면, 그 정확한 수학적 경계 조건은 무엇이며 이를 실사용 소프트웨어/에이전트로 어떻게 구현해야 프런티어 모델 대비 비용-품질 파레토 우위를 달성할 수 있는가?

---

## 2. 형식적 분석 (정리 1–3)

### 2.1 정리 1: 맹목적 반추의 붕괴 (Blind Rumination Collapse)
라운드 $t$에서의 정답 확률을 $p_t$, 오답→정답 복구 확률을 $\alpha$, 정답→오답 오염 확률을 $\beta$라 하면 비검증 반추의 상태 전이는 다음과 같다:

$$p_{t+1} = p_t(1 - \beta) + (1 - p_t)\alpha$$

정상 상태 극한은 $p^* = \frac{\alpha}{\alpha + \beta}$이며, $\beta > \alpha\frac{1-p_0}{p_0}$일 때 $p^* < p_0$이므로 반복할수록 성능이 오히려 붕괴한다.

### 2.2 정리 2: 검증 게이트 단조 반추와 상전이 경계 (Verifier Precision Phase Boundary)
검증기 $V(x, y) \in [0, 1]$를 두고, **기존 최고 후보 $y^*$보다 점수가 엄격히 높을 때만 갱신하는 단조 래치(Monotonic Best-Candidate Latch)**를 적용하면 유효 전이율은 $\alpha^{\mathrm{eff}} = \alpha\tau_{\mathrm{tp}}$, $\beta^{\mathrm{eff}} = \beta\varepsilon_{\mathrm{fp}}$가 된다. 따라서 반추가 단일 패스보다 유리할 필요충분조건은:

$$\frac{\tau_{\mathrm{tp}}}{\varepsilon_{\mathrm{fp}}} > \frac{p_t}{1 - p_t}\cdot\frac{\beta_t}{\alpha_t}$$

특히 컴파일러·단위 테스트·JSON 스키마·정규식·체크리스트 검증기처럼 위양성이 0인 건전한 검증기($\varepsilon_{\mathrm{fp}} = 0$)에서는 정답 오염이 원천 차단되어 정확도가 라운드마다 단조 상승한다:

$$p_K = 1 - (1 - p_0)\prod_{t=1}^{K-1}(1 - \alpha_t\tau_{\mathrm{tp}})$$

### 2.3 정리 3: 조기 종료 기대 비용과 프런티어 우위 구간
라운드 1에서 이미 통과한 과제($p_0$ 비율)는 즉시 조기 종료(Early-Exit)하고, 실패한 과제만 선형 $O(K)$ 델타 메모리(전체 실패 대화 로그를 누적하지 않고 `원본 과제 + 현재 최고 후보 + 압축된 검증 실패 진단`만 전달)로 반추하면 기대 라운드 수는:

$$\mathbb{E}[T] = 1 + (1 - p_0)\sum_{t=1}^{K-1}\prod_{j=1}^{t-1}(1 - \alpha_j\tau_{\mathrm{tp}})$$

프런티어 대 저등급 토큰 가격비 $r = c_f / c_s$에 대해 $\mathbb{E}[T] < r$인 모든 구간에서 비용 우위가 성립한다.

---

## 3. 실사용 시스템 설계: RumiGate

이론적 조건을 그대로 구현한 외부 의존성 0개 Python CLI · SDK · MCP 서버 **RumiGate**의 5대 구성요소는 다음과 같다:
1. **결정론적·하이브리드 검증기 5종**: `PythonCodeVerifier`(AST + 격리 서브프로세스 테스트 실행), `JSONSchemaVerifier`, `RegexVerifier`, `RubricChecklistVerifier`, `ShellCommandVerifier`, `CompositeVerifier`.
2. **4축 직교 비평 렌즈 (Orthogonal Critique Lenses)**: 매 라운드마다 `Correctness(논리/결함)` → `Adversarial(경계값/반례)` → `Constraint(계약/형식)` → `Synthesis(최소 정제)` 렌즈를 순환 적용해 저등급 모델의 모드 붕괴(같은 실수 반복)를 방지한다.
3. **단조 최고 후보 래치 (Monotonic Latch)**: 점수가 하락한 수정안은 즉시 기각해 정답 오염을 0건으로 막는다.
4. **선형 $O(K)$ 델타 메모리**: 라운드가 늘어도 프롬프트 길이가 $O(K^2)$로 폭증하지 않는다.
5. **진동 감지 조기 중단 & 하이브리드 에스컬레이션**: 동일 후보 반복(`A → B → A`)이나 정체를 감지하면 즉시 중단하고, 필요 시 미해결 테일 과제만 상위 모델(`--escalate-model`)로 에스컬레이션한다.

---

## 4. 4가지 실증 연구 결과 (100% 재현 가능)

### 연구 1: 반추 라운드별 정확도 동역학 ($N = 10{,}000$)
![Study 1 Dynamics](figures/fig1_dynamics.png)

| 전략 | $K=1$ | $K=5$ | $K=8$ | 변화량 ($K=1 \to 8$) |
|---|---:|---:|---:|---:|
| 단일 패스 (Baseline) | 47.9% | 47.9% | 47.9% | 0.0 pp |
| **맹목적 반추 (No Gate)** | 47.6% | 29.5% | **21.5%** | **-26.1 pp (붕괴)** |
| 직교 프롬프트만 (No Gate) | 47.6% | 55.1% | 52.2% | +4.6 pp (재하락) |
| RumiGate (노이즈 검증기 $\varepsilon_{fp}{=}0.06$) | 47.5% | 79.1% | 86.5% | **+39.0 pp** |
| **RumiGate (건전 검증기 $\varepsilon_{fp}{=}0$)** | 47.5% | **82.9%** | **90.8%** | **+43.3 pp (단조 상승)** |

### 연구 2: 검증기 정밀도 상전이 위상도 ($\varepsilon_{fp} \times \tau_{tp}$)
![Study 2 Phase Boundary](figures/fig2_phase_boundary.png)

정리 2가 예측한 $0\,\mathrm{pp}$ 위상 경계선이 히트맵 중앙을 정확히 양분한다. 경계선 위쪽(결정론적 검증기·강한 체크리스트)에서는 최대 $+38\,\mathrm{pp}$의 향상이 나타나지만, 경계선 아래쪽(검증기 위양성이 높은 순수 주관적 자기평가)에서는 반추할수록 성능이 손상된다.

### 연구 3: 40개 실제 실행 가능 멀티도메인 벤치마크 및 6-Way 절제 실험
Python 코드(10), JSON 계약(10), 정규식(10), 기술 포스트모템 루브릭(10) 총 40개 과제를 실제 RumiGate 엔진과 샌드박스 검증기로 실행한 결과:

![Study 3 Benchmark](figures/fig3_benchmark_ablation.png)

| 전략 | 통과율 | 평균 라운드 | 평균 입력 토큰 | 정답 오염 건수 | 비용 ($/1k) |
|---|---:|---:|---:|---:|---:|
| Single-Pass ($K=1$) | 35.0% | 1.00 | 54.0 | 0 | $0.089 |
| Blind Rumination (No Gate) | 35.0% | 3.77 | 587.9 | **5건** | $0.416 |
| Self-Consistency (Majority@5) | 20.0% | 5.00 | 270.0 | 0 | $0.445 |
| RumiGate w/o Delta-Memory ($O(K^2)$) | 70.0% | 2.38 | 439.9 | 0 | $0.267 |
| **RumiGate (Full)** | **70.0%** | **2.38** | **355.9 (-19.1%)** | **0건** | **$0.246** |

주목할 발견: 단일 패스 정확도가 50% 미만(35.0%)일 때 병렬 다수결(Self-Consistency@5)은 콩도르세 배심원 정리의 역전에 의해 오히려 **20.0%로 하락**했다. 반면 RumiGate는 정답 오염 0건으로 통과율을 **2.0배(35.0% → 70.0%)** 끌어올렸고, 델타 메모리로 $O(K^2)$ 대비 입력 토큰을 **19.1%** 절감했다.

### 연구 4: 2026년 실제 API 단가 기반 비용-품질 파레토 프런티어
![Study 4 Pareto](figures/fig4_pareto_cost.png)

- **`gemini-3.8-flash + RumiGate`**: 통과율 35.0% → **70.0%**, 비용 **$0.101 / 1k tasks** (`claude-sonnet-4-6` 대비 **10.5배 저렴**)
- **`Hybrid Cascade (gpt-5-mini RumiGate + 미해결 30% 테일만 claude-sonnet-4-6)`**: **96.4% 통과율**, 비용 **$0.587 / 1k tasks** — 순수 `claude-opus-4-6` 단일 패스(92.5%, $5.310/1k)보다 **더 높은 정확도를 9.0배 저렴한 비용으로 달성**!

---

## 5. 결론: 언제 반추해야 하고, 언제 하지 말아야 하는가?

- **반추가 압도적으로 유효한 영역**: 검증 비용이 생성 비용보다 훨씬 작은 비대칭 검증 과제(코드·테스트, JSON/SQL 스키마, 정규식, 수학/제약, 구조적 체크리스트) — 저등급 AI + RumiGate 조합으로 프런티어급 품질을 3~10배 저렴하게 달성할 수 있다.
- **반추를 쓰면 안 되는 영역**: 신뢰할 만한 검증기 없이 약한 모델 스스로 주관적 품질을 판정해야 하는 영역($\varepsilon_{fp}$ 높음)이나, 모델 자체가 필수 지식을 전혀 보유하지 못한 지식 한계($\alpha_t \approx 0$) 영역 — 이때는 맹목적 반추를 중단하고 상위 모델로 즉시 에스컬레이션해야 한다.

---

## 참고 문헌
1. Huang, J. et al. (2024). *Large Language Models Cannot Self-Correct Reasoning Yet*. ICLR 2024 (`arXiv:2310.01798`).
2. Madaan, A. et al. (2023). *Self-Refine: Iterative Refinement with Self-Feedback*. NeurIPS 2023 (`arXiv:2303.17651`).
3. Shinn, N. et al. (2023). *Reflexion: Language Agents with Verbal Reinforcement Learning*. NeurIPS 2023 (`arXiv:2303.11366`).
4. Wang, X. et al. (2023). *Self-Consistency Improves Chain of Thought Reasoning in Language Models*. ICLR 2023 (`arXiv:2203.11171`).
5. Snell, C. et al. (2024). *Scaling LLM Test-Time Compute Optimally Can Be More Effective Than Scaling Model Parameters* (`arXiv:2408.03314`).
6. Zhang, Y. et al. (2024). *Small Language Models Need Strong Verifiers to Self-Correct Reasoning* (`arXiv:2404.17140`).
7. Kumar, A. et al. (2024). *Training Language Models to Self-Correct via Reinforcement Learning (SCoRe)* (`arXiv:2409.12917`).
8. Muennighoff, N. et al. (2025). *s1: Simple Test-Time Scaling*. EMNLP 2025 (`arXiv:2501.19393`).
