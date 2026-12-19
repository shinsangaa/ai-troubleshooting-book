# Pandas에서 if문을 사용하면 왜 오류가 발생할까?

## 1. 문제 발생 배경

AICE Associate 시험을 준비하던 중, 와인 품질 데이터를 활용하여
이진 분류를 위한 종속변수(label)를 생성하는 문제를 공부했다.

문제의 조건은 다음과 같다.

- quality가 7 이상이면 1
- quality가 7 미만이면 0

강사님은 다음과 같이 코드를 작성했다.

```python
df["label"] = (df["quality"] >= 7).astype(int)
```

하지만 당시 나는 Python의 기본 조건문인 if-else를 활용해도
동일한 결과를 얻을 수 있을 것이라고 생각했다.

## 2. 오류 메시지 또는 잘못 작성한 코드

### 내가 작성한 코드

```python
if df["quality"] >= 7:
    df["label"] = 1
else:
    df["label"] = 0
```

이 코드는 일반적인 Python 조건문처럼 보이지만,
Pandas DataFrame의 열을 대상으로 실행하면 오류가 발생한다.

### 재현용 데이터

문제를 쉽게 이해하기 위해 간단한 예제 데이터를 생성했다.

```python
import pandas as pd

df = pd.DataFrame({
    "quality": [5, 7, 8, 6]
})
```

### 오류 메시지

```text
ValueError: The truth value of a Series is ambiguous.
```

위 오류는 Pandas 2.2.3 환경에서 재현하였다.

## 3. 원인 분석

Python의 if문은 조건식에 대한 하나의 참(True) 또는
거짓(False) 판단이 필요하다.

예를 들어 다음 코드는 정상적으로 실행된다.

```python
quality = 8

if quality >= 7:
    print(1)
else:
    print(0)
```

하지만 Pandas에서 `df["quality"]`는 하나의 값이 아니라
여러 값을 포함하는 Series 객체이다.

다음 코드를 실행하여 조건식의 결과를 확인해 보자.

```python
print(df["quality"] >= 7)
```

실행 결과:

```text
0    False
1     True
2     True
3    False
Name: quality, dtype: bool
```

조건식이 하나의 True 또는 False를 반환하는 것이 아니라,
각 행에 대한 비교 결과를 포함하는 Boolean Series를 반환한다.

Python은 여러 개의 비교 결과를 하나의 참 또는 거짓으로
판단할 수 없기 때문에 ValueError가 발생한다.

| 구분 | 일반적인 Python 변수 | Pandas Series |
|---|---|---|
| 대상 | 단일 값 | 여러 값 |
| 비교 결과 | Boolean 값 | Boolean Series |
| if문에 직접 사용 | 가능 | 불가능 |

즉, 문제는 if문 자체가 아니라 조건식의 반환값에 있다.

## 4. 해결 과정 및 결과

### 방법 1. Boolean Series와 astype() 사용 (권장)

```python
df["label"] = (df["quality"] >= 7).astype(int)
```

이 코드는 다음 두 단계로 동작한다.

1. 각 행의 quality가 7 이상인지 비교한다.
2. 비교 결과를 정수형으로 변환한다.

Boolean 값을 정수형으로 변환하면 다음과 같다.

- True → 1
- False → 0

실행 결과:

| index | quality | label |
|---|---:|---:|
| 0 | 5 | 0 |
| 1 | 7 | 1 |
| 2 | 8 | 1 |
| 3 | 6 | 0 |

Pandas는 이러한 벡터화 연산을 통해 여러 데이터를
개별 반복문 없이 처리할 수 있다.

### 방법 2. apply()와 조건 표현식 사용

if-else를 활용하고 싶다면 apply()를 사용할 수도 있다.

```python
df["label"] = df["quality"].apply(
    lambda x: 1 if x >= 7 else 0
)
```

apply()는 이 예제에서 각 값을 함수에 전달하므로,
조건 표현식은 한 번에 하나의 값을 대상으로 동작한다.

두 방법은 위 예제에서 동일한 결과를 반환한다.

다만 이번 문제처럼 단순한 조건 비교와 자료형 변환만
필요한 경우에는 방법 1을 사용하는 것이 간결하고,
일반적으로 실행 효율도 좋다.

### 주의 사항

오류 해결 방법을 찾아보면 any()와 all()도 등장한다.

- any(): 조건을 만족하는 값이 하나라도 있는지 확인
- all(): 모든 값이 조건을 만족하는지 확인

그러나 이는 여러 비교 결과를 하나의 Boolean 값으로
변환하는 방법이다.

이번 문제의 목적은 각 행에 개별적으로 label을 부여하는
것이므로 적절한 해결 방법이 아니다.

## 5. 배운 점 및 재발 방지

Python의 기본 문법을 알고 있더라도 Pandas에서
동일한 방식으로 사용할 수 있는 것은 아니라는 점을 배웠다.

앞으로 Pandas에서 조건문을 사용할 때는 다음 사항을
먼저 확인하려고 한다.

- 처리하려는 대상이 단일 값인지 Series인지 확인한다.
- 조건식이 어떤 자료형을 반환하는지 확인한다.
- 여러 행을 처리할 때는 벡터화 연산을 우선 고려한다.
- 오류 메시지가 발생한 이유를 이해한 후 코드를 수정한다.

단순히 강사님의 코드를 외우는 것보다, 내가 작성한 코드가
왜 동작하지 않는지 이해하는 것이 중요하다는 것을 배웠다.

## 참고 자료

- [Pandas 공식 문서 - Using if/truth statements with pandas](https://pandas.pydata.org/docs/user_guide/gotchas.html#using-if-truth-statements-with-pandas)
- [Pandas 공식 문서 - Series.astype](https://pandas.pydata.org/docs/reference/api/pandas.Series.astype.html)
