# MLE, Loss, and Gradient Descent

## 1. 최대우도추정

최대우도추정(Maximum Likelihood Estimation, MLE)은 관측된 데이터를 가장 그럴듯하게 만드는 매개변수를 찾는 방법이다.

```math
\hat{\theta}
=
\arg\max_{\theta} P(D \mid \theta)
```

데이터 \(D\)는 고정하고, 매개변수 \(\theta\)를 바꾸면서 가능도가 가장 커지는 값을 찾는다.

언어 모델에서는 문맥 \(c_i\)와 실제 다음 토큰 \(y_i\)가 주어졌을 때 다음 가능도를 최대화한다.

```math
L(\theta)
=
\prod_{i=1}^{N} P_{\theta}(y_i \mid c_i)
```

여기서 \(\theta\)는 모델의 모든 가중치와 편향을 묶은 매개변수다.

---

## 2. 로그우도와 손실함수

가능도는 여러 확률의 곱으로 이루어져 있으므로 로그를 취해 합으로 바꾼다.

```math
\log L(\theta)
=
\sum_{i=1}^{N}
\log P_{\theta}(y_i \mid c_i)
```

가능도와 로그우도는 클수록 좋다.

경사하강법으로 최소화하기 위해 로그우도에 음수를 붙여 손실함수를 만든다.

```math
J(\theta)
=
-\log L(\theta)
```

따라서 언어 모델의 손실함수는 다음과 같다.

```math
J(\theta)
=
-\sum_{i=1}^{N}
\log P_{\theta}(y_i \mid c_i)
```

결국 다음 두 문제는 같은 매개변수를 답으로 갖는다.

```math
\arg\max_{\theta} L(\theta)
=
\arg\min_{\theta} J(\theta)
```

즉, **가능도를 크게 만드는 것과 음의 로그우도 손실을 작게 만드는 것은 같다.**

---

## 3. 손실이란 무엇인가

한 학습 사례에서 실제 정답 토큰에 모델이 부여한 확률을 \(p\)라고 하면 손실은 다음과 같다.

```math
J=-\log p
```

정답 확률이 낮으면 손실이 크다.

```math
-\log 0.1 \approx 2.30
```

정답 확률이 높으면 손실이 작다.

```math
-\log 0.8 \approx 0.22
```

따라서 손실을 줄인다는 것은 매개변수를 바꾸어 실제 정답 토큰의 확률을 높인다는 뜻이다.

---

## 4. 그래디언트

손실함수를 각 매개변수로 편미분한 값을 모은 벡터가 그래디언트다.

```math
\nabla J(\theta)
=
\begin{bmatrix}
\frac{\partial J}{\partial \theta_1} \\
\frac{\partial J}{\partial \theta_2} \\
\vdots \\
\frac{\partial J}{\partial \theta_m}
\end{bmatrix}
```

그래디언트의 각 성분은 해당 매개변수를 조금 증가시켰을 때 손실이 어떻게 변하는지를 나타낸다.

- 양수: 매개변수를 증가시키면 손실이 증가하는 경향
- 음수: 매개변수를 증가시키면 손실이 감소하는 경향
- 절댓값이 큼: 그 방향의 경사가 가파름

그래디언트는 현재 위치에서 손실이 가장 빠르게 증가하는 방향을 나타낸다.

---

## 5. 경사하강법

손실을 줄이기 위해 그래디언트의 반대 방향으로 매개변수를 이동한다.

```math
\theta^{(t+1)}
=
\theta^{(t)}
-
\eta \nabla J(\theta^{(t)})
```

여기서 \(\eta\)는 학습률이다.

- 그래디언트: 손실이 증가하는 방향을 계산
- 경사하강법: 그 반대 방향으로 매개변수를 이동

즉, 그래디언트는 방향 정보이고 경사하강법은 그 정보를 사용하는 갱신 방법이다.

---

## 6. 매개변수와 그래디언트

매개변수 벡터는 손실함수 위에서의 현재 위치다.

```math
\theta
=
\begin{bmatrix}
x \\
y
\end{bmatrix}
```

그래디언트는 그 위치에서 측정한 경사다.

```math
\nabla J(x,y)
=
\begin{bmatrix}
\frac{\partial J}{\partial x} \\
\frac{\partial J}{\partial y}
\end{bmatrix}
```

매개변수를 바꾸면 손실함수 위의 위치가 바뀐다. 따라서 새로운 위치에서는 그래디언트도 다시 계산해야 한다.

```math
\theta^{(1)}
=
\theta^{(0)}
-
\eta \nabla J(\theta^{(0)})
```

그다음 새 위치에서 다음 값을 계산한다.

```math
\nabla J(\theta^{(1)})
```

그래디언트는 고정된 벡터가 아니라 현재 매개변수의 위치에 따라 달라지는 벡터다.

---

## 7. 한 변수가 다른 그래디언트 성분에 영향을 주는 이유

손실함수가 다음과 같다고 하자.

```math
J(x,y)=(xy-6)^2
```

각 변수에 대한 편미분은 다음과 같다.

```math
\frac{\partial J}{\partial x}
=
2(xy-6)y
```

```math
\frac{\partial J}{\partial y}
=
2(xy-6)x
```

\(y\)에 대한 편미분 식에도 \(x\)가 포함되어 있다.

따라서 \(x\)만 바꾸더라도 \(y\) 방향의 경사인 \(\frac{\partial J}{\partial y}\)가 달라질 수 있다.

편미분할 때 다른 변수를 고정한다는 것은 **미분하는 순간 다른 변수를 움직이지 않는다는 뜻**이다. 편미분 결과가 다른 변수와 무관하다는 뜻은 아니다.

---

## 8. 실제 언어 모델의 학습 흐름

1. 문맥을 입력한다.
2. 모델이 다음 토큰의 확률분포를 출력한다.
3. 실제 정답 토큰의 확률을 확인한다.
4. 음의 로그우도 손실을 계산한다.
5. 역전파로 그래디언트를 계산한다.
6. 경사하강법이나 Adam으로 매개변수를 갱신한다.
7. 새로운 위치에서 손실과 그래디언트를 다시 계산한다.

```math
P_{\theta}(y_i \mid c_i)
\rightarrow
J(\theta)
\rightarrow
\nabla J(\theta)
\rightarrow
\theta \text{ 갱신}
```

역전파는 그래디언트를 계산하고, 경사하강법이나 Adam은 그 그래디언트를 이용해 매개변수를 갱신한다.

---

## 핵심 정리

- 최대우도추정은 관측 데이터를 가장 잘 설명하는 매개변수를 찾는다.
- 언어 모델의 가능도는 실제 다음 토큰의 조건부확률을 곱해 만든다.
- 가능도의 음의 로그를 손실함수로 사용한다.
- 그래디언트는 손실함수를 각 매개변수로 편미분한 벡터다.
- 경사하강법은 그래디언트의 반대 방향으로 매개변수를 이동시킨다.
- 매개변수가 바뀌면 위치가 달라지므로 그래디언트도 다시 계산한다.

```math
\text{Likelihood}
\rightarrow
\text{Negative Log-Likelihood}
\rightarrow
\text{Gradient}
\rightarrow
\text{Gradient Descent}
```

> 매개변수는 손실함수 위에서의 현재 위치이고, 그래디언트는 그 위치에서의 경사다.
