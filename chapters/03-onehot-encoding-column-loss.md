# 원핫인코딩 후 기존 DataFrame의 컬럼이 사라진 이유

## 1. 문제 발생 배경

AICE Associate 시험에서 판매량을 예측하는 회귀 문제를 풀던 중, 데이터 전처리 과정에서 어려움을 겪었다.

먼저 지정된 범주형 컬럼 1개에 라벨인코딩을 적용하고, 이후 나머지 범주형 컬럼 5개를 원핫인코딩하기 위해 `onehot_list`에 컬럼명을 저장했다.

원핫인코딩을 수행한 후 다음 셀에서 `train_test_split()`으로 학습용 데이터와 검증용 데이터를 분리하려고 했다. 그런데 DataFrame을 확인해 보니 원핫인코딩으로 생성된 컬럼만 남아 있었고, 기존 수치형 컬럼과 라벨인코딩한 컬럼, 종속변수까지 사라져 있었다.

당시에는 원핫인코딩 함수의 반환값을 정확하게 이해하지 못했고, 기존 컬럼과 인코딩한 컬럼을 다시 합치는 과정에서도 어려움을 겪었다.

## 2. 오류 메시지 또는 잘못 작성한 코드

### 2.1 시험 당시 시도했던 방법

시험장에서 문제를 해결하기 위해 다음과 같은 순서로 시도했다.

1. `get_dummies()`를 사용하여 원핫인코딩을 수행하고 결과를 `df`에 저장했다. 다음 셀에서 원핫인코딩된 컬럼만 남아 있는 것을 발견했다.
2. 기존 DataFrame에서 `df[onehot_list]`에 원핫인코딩 결과만 대입하려고 했지만 오류가 발생했다.
3. 원본에서 원핫인코딩할 컬럼을 제거하고 나머지 컬럼을 따로 저장한 후, 인코딩 결과와 다시 결합하려고 했다.
4. 두 DataFrame을 가로로 결합하는 `concat()` 함수가 생각나지 않아 `merge()`를 사용하려고 했다.
5. 오픈북 시험에서 제공된 Pandas 공식 문서를 찾아봤으나, 공통 컬럼 없이 인덱스로 결합하는 방법을 찾지 못했다. 여러 가지 코드를 시도했지만 결국 문제를 해결하지 못했다.

이 과정에서 30분 이상을 소모했다. 이후 남은 문제들의 코드를 작성했고 일부 셀이 실행되었지만, 전처리가 의도한 대로 완료되지 않았으므로 모델 학습과 평가가 정상적으로 이루어졌는지는 확신할 수 없었다.

시험 종료 후 확인해 보니 처음부터 `get_dummies()`의 `columns` 매개변수를 사용했다면 데이터를 따로 분리하거나 다시 결합할 필요가 없었다.

> 아래 코드는 시험 당시의 정확한 원본 코드를 복원한 것이 아니라, 기억나는 시도와 발생한 문제를 바탕으로 작성한 재현용 예제이다. 실제 시험 데이터는 사용하지 않았다. 예제는 Pandas 2.2.3 환경에서 검증했다.

### 2.2 재현용 데이터 생성

실제 시험에서는 범주형 컬럼 5개를 원핫인코딩했지만, 설명을 위해 예제에서는 2개만 사용한다. `store_code`는 앞서 라벨인코딩이 완료된 컬럼이라고 가정한다.

```python
import pandas as pd

df = pd.DataFrame({
    "sales": [100, 150, 200],
    "price": [5000, 7000, 9000],
    "store_code": [0, 1, 0],
    "region": ["A", "B", "A"],
    "season": ["spring", "summer", "fall"]
})

onehot_list = ["region", "season"]
```

| sales | price | store_code | region | season |
|---:|---:|---:|---|---|
| 100 | 5000 | 0 | A | spring |
| 150 | 7000 | 1 | B | summer |
| 200 | 9000 | 0 | A | fall |

`sales`는 판매량을 나타내는 종속변수이며, `price`, `store_code`, `region`, `season`은 독립변수이다.

### 2.3 잘못된 방법 1: 원핫인코딩할 컬럼만 전달한 후 df에 저장하기

```python
# 재현할 때 원본 df는 보존한다.
df_wrong = pd.get_dummies(df[onehot_list], dtype=int)
print(df_wrong)
```

실행 결과:

| region_A | region_B | season_fall | season_spring | season_summer |
|---:|---:|---:|---:|---:|
| 1 | 0 | 0 | 1 | 0 |
| 0 | 1 | 0 | 0 | 1 |
| 1 | 0 | 1 | 0 | 0 |

`get_dummies()`에 원핫인코딩할 컬럼만 전달했으므로 원본의 `sales`, `price`, `store_code`는 결과에 포함되지 않는다.

시험장에서처럼 이 결과를 `df`에 그대로 저장하면 기존 데이터프레임이 인코딩 결과로 덮어써진다.

```python
# 기존 df를 덮어쓰는 방식 (주의)
# df = pd.get_dummies(df[onehot_list], dtype=int)
```

### 2.4 잘못된 방법 2: 기존 컬럼에 원핫인코딩 결과 대입하기

```python
df_wrong = df.copy()
df_wrong[onehot_list] = pd.get_dummies(
    df_wrong[onehot_list], dtype=int
)
```

실행 결과:

```text
ValueError: Columns must be same length as key
```

라벨인코딩은 기존 컬럼 1개를 숫자로 변환하는 데 사용할 수 있지만, 원핫인코딩은 한 컬럼을 여러 컬럼으로 확장할 수 있다. 따라서 기존 2개 컬럼 자리에 새로 생성된 5개 컬럼을 그대로 대입할 수 없다.

### 2.5 잘못된 방법 3: 공통 컬럼 없이 merge() 사용하기

```python
df_remaining = df.drop(columns=onehot_list)
df_onehot = pd.get_dummies(df[onehot_list], dtype=int)

df_remaining.merge(df_onehot)
```

실행 결과(핵심 메시지):

```text
MergeError: No common columns to perform merge on.
```

두 DataFrame에서 공통 컬럼을 찾을 수 없고 인덱스를 사용하라는 설정도 하지 않았으므로 결합에 실패한다.

## 3. 원인 분석

### 3.1 get_dummies()에 전달하는 데이터의 범위

이번 문제의 핵심 원인은 원핫인코딩 자체가 아니라 `pd.get_dummies()`에 어떤 데이터를 전달하고, 반환된 결과를 어디에 저장하는지 충분히 이해하지 못한 것이었다.

| 코드 | 전달하는 데이터 | 반환 결과 |
|---|---|---|
| `pd.get_dummies(df[onehot_list])` | 선택한 컬럼만 | 해당 컬럼을 인코딩한 DataFrame |
| `pd.get_dummies(df, columns=onehot_list)` | 전체 DataFrame | 기존 컬럼을 유지하면서 지정한 컬럼만 인코딩한 DataFrame |

`df[onehot_list]`는 이미 지정한 컬럼만 선택한 데이터프레임이다. 따라서 그 결과를 다시 `df`에 대입하면 원래 `df`가 가지고 있던 다른 컬럼을 잃게 된다.

### 3.2 concat()과 merge()의 차이

당시에는 원핫인코딩한 DataFrame과 남은 DataFrame을 결합해야 한다는 것까지 생각했으나, 용도에 맞는 함수를 떠올리지 못했다.

| 함수 | 주요 용도 | 결합 기준 |
|---|---|---|
| `pd.concat([df1, df2], axis=0)` | 세로 방향 결합 | 컬럼 이름에 맞춰 행을 추가 |
| `pd.concat([df1, df2], axis=1)` | 가로 방향 결합 | 인덱스에 맞춰 컬럼을 추가 |
| `pd.merge(df1, df2, on="컬럼명")` | 공통 키를 이용한 결합 | 지정한 컬럼 |
| `pd.merge(df1, df2, left_index=True, right_index=True)` | 인덱스 기반 결합 | 양쪽 DataFrame의 인덱스 |

시험 중 공식 문서에서 `merge()`의 공통 컬럼을 이용하는 예제를 보고, 공통 컬럼이 없으면 결합하기 어렵다고 생각했다. 하지만 `merge()`는 인덱스를 결합 키로 사용할 수 있다.

이번처럼 동일한 원본에서 분리한 두 DataFrame의 컬럼을 다시 합치려는 상황에서는 `pd.concat()`을 사용하는 것이 더 간단하다.

## 4. 해결 과정 및 결과

### 4.1 방법 1: get_dummies()의 columns 매개변수 사용하기 (권장)

```python
df_encoded = pd.get_dummies(
    df,
    columns=onehot_list,
    dtype=int
)
```

이 방법은 전체 DataFrame을 전달하고 `columns`를 통해 원핫인코딩할 컬럼만 지정한다.

실행 결과:

| sales | price | store_code | region_A | region_B | season_fall | season_spring | season_summer |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 5000 | 0 | 1 | 0 | 0 | 1 | 0 |
| 150 | 7000 | 1 | 0 | 1 | 0 | 0 | 1 |
| 200 | 9000 | 0 | 1 | 0 | 1 | 0 | 0 |

기존 수치형 컬럼, 라벨인코딩된 컬럼, 종속변수가 모두 유지된 것을 확인할 수 있다. 별도의 `drop()`, `concat()`, `merge()` 과정이 필요하지 않다.

- `dtype=int`: 인코딩 결과를 0과 1의 정수형으로 지정한다.
- `drop_first=True`: 각 범주형 변수에서 첫 번째 범주를 제외한다. 이 옵션은 문제에서 요구하는 경우에 지정한다.

```python
# 첫 번째 범주 제거가 요구된 경우
pd.get_dummies(df, columns=onehot_list, drop_first=True, dtype=int)
```

### 4.2 방법 2: concat()으로 결합하기

시험 당시 생각했던 것처럼 원핫인코딩할 컬럼을 분리하고 나머지 컬럼과 다시 합칠 수도 있다.

```python
# 원본에서 원핫인코딩할 컬럼 제거
df_remaining = df.drop(columns=onehot_list)

# 범주형 컬럼만 원핫인코딩
df_onehot = pd.get_dummies(df[onehot_list], dtype=int)

# 인덱스가 동일한지 확인
assert df_remaining.index.equals(df_onehot.index)

# 가로 방향으로 결합
df_encoded_concat = pd.concat([df_remaining, df_onehot], axis=1)
```

`axis=1`은 컬럼을 가로 방향으로 결합하겠다는 의미이다. 각 DataFrame의 인덱스에 맞춰 데이터가 결합되므로 공통 컬럼을 만들 필요가 없다.

여기서 `onehot_list`는 이미 리스트이므로 `df.drop([onehot_list], axis=1)`처럼 대괄호를 추가하면 중첩된 리스트가 전달된다. 대신 `df.drop(columns=onehot_list)` 또는 `df.drop(onehot_list, axis=1)`을 사용한다.

### 4.3 방법 3: 인덱스를 기준으로 merge() 사용하기

시험 당시에는 기억하지 못했지만, 다음과 같이 `merge()`를 사용해도 결합할 수 있다.

```python
df_encoded_merge = df_remaining.merge(
    df_onehot,
    left_index=True,
    right_index=True
)
```

- `left_index=True`: 왼쪽 DataFrame의 인덱스를 결합 기준으로 사용한다.
- `right_index=True`: 오른쪽 DataFrame의 인덱스를 결합 기준으로 사용한다.

단, 각 인덱스가 동일한 샘플을 의미하는지 확인해야 한다. 인덱스가 서로 다르거나 중복되어 있으면 의도하지 않은 행의 누락, 추가 또는 중복이 발생할 수 있다.

위 예제에서는 세 가지 방법으로 생성한 결과가 모두 동일하다.

```python
print(df_encoded.equals(df_encoded_concat))
print(df_encoded.equals(df_encoded_merge))
```

실행 결과:

```text
True
True
```

### 4.4 인코딩 후 데이터 확인하기

인코딩이 완료되었다고 해서 바로 다음 단계로 넘어가기보다는 기존 컬럼과 종속변수가 유지되었는지 먼저 확인하는 것이 좋다.

```python
print(df_encoded.shape)
print(df_encoded.columns)
print(df_encoded.head())

assert len(df_encoded) == len(df)
assert "sales" in df_encoded.columns
```

이후 판매량을 예측하기 위해 독립변수와 종속변수를 분리할 수 있다.

```python
from sklearn.model_selection import train_test_split

X = df_encoded.drop(columns="sales")
y = df_encoded["sales"]

X_train, X_valid, y_train, y_valid = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

여기서 `test_size`와 `random_state`는 예시 값이며 실제 문제에서는 출제 조건에 맞춰 설정해야 한다.

만약 이미 원본 `df`를 덮어써서 기존 컬럼이 사라졌다면, 인코딩 이전의 DataFrame을 복원하거나 데이터 로딩 셀부터 필요한 전처리 셀을 다시 순서대로 실행해야 한다. 인코딩 결과만 가지고 손실된 수치형 컬럼이나 종속변수를 복원할 수는 없다.

> 위 예시는 시험에서 요구한 전처리 흐름의 오류를 설명하기 위한 것이다. 실제 모델을 개발할 때는 일반화 성능을 올바르게 평가하기 위해 먼저 데이터를 분할한 후 학습 데이터에서 인코딩 기준을 정하고 검증 데이터에 동일한 기준을 적용하는 방법도 고려해야 한다.

## 5. 배운 점 및 재발 방지

이번 시험에서 원핫인코딩의 개념을 알고 있었지만, `get_dummies()` 함수에 전달하는 데이터의 범위와 반환값을 정확히 이해하지 못해 많은 시간을 소모했다.

특히 기존 컬럼과 새로 생성한 컬럼을 다시 합쳐야 한다는 점은 파악했지만, `concat()`이라는 함수가 떠오르지 않아 `merge()`로 해결하려고 여러 코드를 시도했다. 결과적으로 훨씬 간단한 문제를 복잡하게 해결하려고 했던 셈이다.

이번 경험을 통해 함수를 공부할 때 단순히 사용 예제만 외우는 것이 아니라, 다음 내용을 함께 확인해야 한다는 것을 배웠다.

- 함수에 전달하는 데이터의 범위는 어디까지인가?
- 주요 매개변수는 어떤 역할을 하는가?
- 함수는 어떤 형태의 결과를 반환하는가?
- 실행 후 행과 컬럼의 구성이 어떻게 달라졌는가?
- 비슷한 역할을 하는 함수들은 어떠한 상황에서 사용하는가?

또한 시험 중 오류가 발생했을 때는 같은 방법을 반복해서 시도하기보다, 먼저 입력 데이터와 반환값을 확인하고 필요하다면 원본 데이터를 복원하여 문제를 다시 접근해야겠다고 생각했다.

앞으로 지정된 컬럼만 원핫인코딩할 때는 다음 코드를 기억하려고 한다.

```python
pd.get_dummies(df, columns=onehot_list)
```

두 DataFrame의 컬럼을 동일한 인덱스에 맞춰 합쳐야 할 때는 다음 코드를 기억하려고 한다.

```python
pd.concat([df1, df2], axis=1)
```

시험에서는 문제를 해결하지 못했지만, 이후 원인을 분석하고 재현하면서 각 함수의 차이와 올바른 사용법을 이해할 수 있었다.

## 참고 자료

- [Pandas 공식 문서 - pandas.get_dummies](https://pandas.pydata.org/docs/reference/api/pandas.get_dummies.html)
- [Pandas 공식 문서 - pandas.concat](https://pandas.pydata.org/docs/reference/api/pandas.concat.html)
- [Pandas 공식 문서 - DataFrame.merge](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.merge.html)
- [Pandas 공식 문서 - DataFrame.drop](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.drop.html)
