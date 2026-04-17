# Sensitivity Layer Analysis Algorithms

Sensitivity layer analysis is a key step in model quantization. By evaluating the sensitivity of each layer to quantization, developers can determine which layers should maintain high precision (such as float16 or bfloat16) and which layers can be quantized (such as int8 or int4), thereby achieving optimal inference performance while ensuring model accuracy.

msModelSlim provides multiple sensitivity layer analysis algorithms, which are mainly evaluated based on the statistical features of activation values.

### Algorithm Description

#### 1. Standard deviation (std) algorithm {#1-std-standard-deviation--- standard deviation algorithm}

##### Algorithm Principles
- Calculate the maximum value (max_value), minimum value (min_value), and standard deviation (std) of the activation values.
- The sensitivity score is evaluated using the following formula:
  \[ score = \frac{\max(|max\_value|, |min\_value|)}{std} \]
- This score reflects the degree of data variation relative to its range.

##### Usage scenario
- **Recommended for**: common quantization scenarios, as the preferred benchmark evaluation method.
- **Advantages**:
  - The calculation overhead is extremely low, and the performance is excellent.
  - It is very sensitive to the overall changes in data distribution.
  - It intuitively reflects the relationship between the data fluctuation and dynamic range.
- **Characteristics**:
  - **A larger standard deviation** indicates that the data distribution is more scattered. A smaller score indicates that the layer is more tolerant to quantization errors (insensitive).
  - **A larger dynamic range** indicates that the data span is larger. A larger score indicates that the layer is more likely to generate large truncation or rounding errors during quantization (sensitive).

#### 2. Quantile-based algorithm {#2-quantile-quantile-based--- quantile-based algorithm}

##### Algorithm Principles
- Calculate the first quartile (Q1) and third quartile (Q3) of the activation values.
- The sensitivity score is evaluated using the following formula:
  \[ score = \frac{2 \times max\_abs}{254 \times (Q3 - Q1)} \]
- In the formula, `max_abs` is the maximum absolute value of the activation values. This algorithm evaluates the distribution characteristics based on the interquartile range (IQR).

##### Usage scenario
- **Recommended for**: scenarios where the data distribution has a long tail effect or contains a small number of extreme outliers.
- **Advantages**:
  - **High robustness**: The algorithm is insensitive to a small number of outliers because quantiles are used.
  - It can more accurately reflect the performance of most data during quantization.
- **Characteristics**:
  - **The larger the IQR**, the more dispersed the middle 50% of the data is, and the smaller the score is. In this case, the layer is less sensitive to quantization.
  - **The larger the max_abs**, the larger the overall dynamic range is, and the larger the score is. In this case, the layer is more sensitive to quantization.

#### 3. Kurtosis-based algorithm {#3-kurtosis-kurtosis-based--- Kurtosis-based algorithm}

##### Algorithm Principles
- Calculates the kurtosis of the activation values.
- Kurtosis formula:
  \[ kurtosis = \frac{E[(X-\mu)^4]}{\sigma^4} - 3 \]
- Kurtosis measures the sharpness of the data distribution around the mean and the thickness of the tails.

##### Usage scenario
- **Recommended for**: scenarios where the impact of extreme values in the activation value distribution needs to be accurately identified, or scenarios where high-precision fine-grained quantization is required.
- **Advantages**:
  - Effectively identifies the sharpness of the distribution.
  - Is very sensitive to extreme values (tail features), which helps identify potential accuracy bottleneck layers.
- **Characteristics**:
  - **The larger the kurtosis value**, the more concentrated the distribution is around the mean and the thicker the tail (heavy-tailed distribution). A larger score indicates that the layer is more sensitive to quantization.
  - **The closer the kurtosis value is to 0**, the closer the distribution is to the normal distribution. A smaller score indicates that the layer is less sensitive to quantization.

### How to Select an Algorithm

| Requirement| Recommended Algorithm| Reason|
| :--- | :--- | :--- |
| Quick preliminary evaluation| **std** | The calculation is the fastest, covering most common distributions.|
| Outliers are present.| **quantile** | Eliminates the interference of outliers and focuses on the main distribution.|
| Pursuit of ultimate accuracy retention| **kurtosis** | Captures tail features and identifies the most vulnerable layer.|

> **Note**: In practice, you are advised to make a comprehensive judgment based on the results of multiple algorithms. If a layer is highly sensitive to quantization under multiple algorithms, you should preferentially consider setting it as a non-quantized layer.
