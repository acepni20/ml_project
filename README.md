[README.md](https://github.com/user-attachments/files/22134177/README.md)
# ml_autoGPR

## Aksiyon Listesi:
- Aşağıda verilen benchmarklar arasından seçim yapabilir miyiz? 
    - Seçim yaparken problemlerin özelliklerinin çeşitliliğini sağlamaya çalışacağız.
    - Bu özellikler şu şekilde olabilir, anahtar kelimeleri sağlamak açısıdan ingilizce ifadeler ile:
        - **Dimensionality**: Functions can be tested in low (2–10) or high (50–100) dimensions; specific D values are noted for CEC problems.
        - **Modality**: Unimodal functions have one global optimum; multimodal have multiple local optima.
        - **Separability**: Separable functions allow independent variable optimization; non-separable have interdependencies.
        - **Shifted/Non-shifted**: Non-shifted functions have optima at the origin; shifted versions displace the optimum.
        - **Continuity**: All listed functions are continuous (real-valued variables).
        - **Constraints**: CEC problems are constrained with linear/nonlinear equality/inequality constraints as specified.
        - **Convexity**: Convex functions have a single global optimum; non-convex have complex landscapes.
        - **Noise**: Noisy Sphere includes random perturbations; others are deterministic.
        - **Symmetry**: Symmetric functions are invariant under certain transformations; asymmetric have irregular landscapes.

## Benchmark Problemleri

| Function                           | Dimensionality | Modality         | Separability      | Shifted/Non-shifted | Continuity | Constraints   | Convexity   | Noise       | Symmetry    |
|------------------------------------|---------------|------------------|-------------------|---------------------|------------|---------------|-------------|-------------|-------------|
| **Sphere**                         | Low/High      | Unimodal         | Separable         | Non-shifted         | Continuous | Unconstrained | Convex      | Noise-free  | Symmetric   |
| **Rastrigin**                      | Low/High      | Multimodal       | Separable         | Non-shifted         | Continuous | Unconstrained | Non-convex  | Noise-free  | Symmetric   |
| **Rosenbrock**                     | Low/High      | Unimodal         | Non-separable     | Non-shifted         | Continuous | Unconstrained | Non-convex  | Noise-free  | Asymmetric  |
| **Griewank**                       | Low/High      | Multimodal       | Non-separable     | Non-shifted         | Continuous | Unconstrained | Non-convex  | Noise-free  | Symmetric   |
| **Schwefel**                       | Low/High      | Multimodal       | Non-separable     | Non-shifted         | Continuous | Unconstrained | Non-convex  | Noise-free  | Asymmetric  |
| **Ackley**                         | Low/High      | Multimodal       | Non-separable     | Non-shifted         | Continuous | Unconstrained | Non-convex  | Noise-free  | Symmetric   |
| **Quadratic**                      | Low/High      | Unimodal         | Separable         | Non-shifted         | Continuous | Unconstrained | Convex      | Noise-free  | Symmetric   |
| **Noisy Sphere**                   | Low/High      | Unimodal         | Separable         | Non-shifted         | Continuous | Unconstrained | Convex      | Noisy       | Symmetric   |
| **F1: Shifted Sphere**             | Low (2D)      | Unimodal         | Separable         | Shifted             | Continuous | Unconstrained | Convex      | Noise-free  | Symmetric   |
| **F2: Schwefel's Problem (2D)**    | Low (2D)      | Multimodal       | Non-separable     | Non-shifted         | Continuous | Unconstrained | Non-convex  | Noise-free  | Asymmetric  |
| **F3: Shifted Rosenbrock (2D)**    | Low (2D)      | Unimodal         | Non-separable     | Shifted             | Continuous | Unconstrained | Non-convex  | Noise-free  | Asymmetric  |
| **F4: Shifted Rastrigin (2D)**     | Low (2D)      | Multimodal       | Separable         | Shifted             | Continuous | Unconstrained | Non-convex  | Noise-free  | Symmetric   |
| **F5: Shifted Griewank (2D)**      | Low (2D)      | Multimodal       | Non-separable     | Shifted             | Continuous | Unconstrained | Non-convex  | Noise-free  | Symmetric   |
| **F6: Shifted Ackley (2D)**        | Low (2D)      | Multimodal       | Non-separable     | Shifted             | Continuous | Unconstrained | Non-convex  | Noise-free  | Symmetric   |
| **F7: FastFractal "DoubleDip" (2D)** | Low (2D)    | Multimodal       | Non-separable     | Non-shifted         | Continuous | Unconstrained | Non-convex  | Noise-free  | Asymmetric  |
| **G01 (CEC 2006)**                 | Low (D=13)    | Unimodal         | Non-separable     | Shifted             | Continuous | Constrained (9 nonlinear inequality) | Convex      | Noise-free  | Symmetric   |
| **G02 (CEC 2006)**                 | High (D=20)   | Multimodal       | Non-separable     | Shifted             | Continuous | Constrained (2 nonlinear inequality) | Non-convex  | Noise-free  | Asymmetric  |
| **G04 (CEC 2006)**                 | Low (D=5)     | Unimodal         | Non-separable     | Shifted             | Continuous | Constrained (6 nonlinear inequality) | Convex      | Noise-free  | Symmetric   |
| **G06 (CEC 2006)**                 | Low (D=2)     | Multimodal       | Non-separable     | Shifted             | Continuous | Constrained (2 nonlinear inequality) | Non-convex  | Noise-free  | Asymmetric  |
| **G07 (CEC 2006)**                 | Low (D=10)    | Multimodal       | Non-separable     | Shifted             | Continuous | Constrained (3 linear inequality, 5 nonlinear inequality) | Non-convex  | Noise-free  | Asymmetric  |
| **G10 (CEC 2006)**                 | Low (D=8)     | Unimodal         | Non-separable     | Shifted             | Continuous | Constrained (3 linear inequality, 3 nonlinear inequality) | Convex      | Noise-free  | Symmetric   |



## Notes
- All functions are static (no time-varying changes).
- **Suggestions Rationale**: The CEC 2006 problems (e.g., G02 for high-dimensional multimodal non-convex asymmetric constrained; G04 for low-dimensional unimodal convex symmetric constrained) cover most feature options while being constrained. For discrete constrained examples, consider adding the Knapsack Problem (discrete, constrained, multimodal, non-separable). If noisy or dynamic constrained problems are needed, variants like noisy G06 or dynamic extensions from other suites (e.g., CEC 2018 dynamic constrained) can be explored.

## Function Definitions
- **Sphere**: `f(x) = Σx_i^2` (simple, convex, baseline).
- **Rastrigin**: `f(x) = 10n + Σ(x_i^2 - 10cos(2πx_i))` (multimodal, many local optima).
- **Rosenbrock**: `f(x) = Σ100(x_{i+1} - x_i^2)^2 + (1 - x_i)^2` (unimodal, narrow valley).
- **Griewank**: `f(x) = 1 + Σ(x_i^2/4000) - Πcos(x_i/√i)` (multimodal, non-separable).
- **Schwefel**: `f(x) = 418.9829n - Σx_i*sin(√|x_i|)` (multimodal, asymmetric).
- **Ackley**: `f(x) = -20exp(-0.2√(Σx_i^2/n)) - exp(Σcos(2πx_i)/n) + 20 + e` (multimodal, rough landscape).
- **Quadratic**: `f(x) = Σa_i*x_i^2` (convex, simple, positive coefficients).
- **Noisy Sphere**: `f(x) = Σx_i^2 + noise` (convex with random perturbations).
- **F1: Shifted Sphere**: `f(x) = Σ(x_i - o_i)^2 + bias` (shifted, convex, unimodal).
- **F2: Schwefel's Problem**: `f(x) = Σ|x_i| + Π|x_i|` (multimodal, non-separable, 2D).
- **F3: Shifted Rosenbrock**: `f(x) = Σ100((x_{i+1} - o_{i+1}) - (x_i - o_i)^2)^2 + (1 - (x_i - o_i))^2 + bias` (shifted, unimodal).
- **F4: Shifted Rastrigin**: `f(x) = 10n + Σ((x_i - o_i)^2 - 10cos(2π(x_i - o_i))) + bias` (shifted, multimodal).
- **F5: Shifted Griewank**: `f(x) = 1 + Σ((x_i - o_i)^2/4000) - Πcos((x_i - o_i)/√i) + bias` (shifted, multimodal).
- **F6: Shifted Ackley**: `f(x) = -20exp(-0.2√(Σ(x_i - o_i)^2/n)) - exp(Σcos(2π(x_i - o_i))/n) + 20 + e + bias` (shifted, multimodal).
- **F7: FastFractal "DoubleDip"**: A fractal-based multimodal function with complex, non-separable, asymmetric landscape (specific formula varies, often proprietary or implementation-specific).
- **G01 (CEC 2006)**: Quadratic objective with nonlinear inequalities (engineering design-inspired).
- **G02 (CEC 2006)**: Multimodal with cosines and nonlinear inequalities.
- **G04 (CEC 2006)**: Quadratic with nonlinear inequalities.
- **G06 (CEC 2006)**: Cubic with nonlinear inequalities.
- **G07 (CEC 2006)**: Quadratic with cross terms, linear/nonlinear inequalities.
- **G10 (CEC 2006)**: Linear with linear/nonlinear inequalities.

For full definitions of CEC 2006 problems, refer to the original technical report.



Not: Burada şu aşamada modelleme kısmı ile ilgilendiğimiz için topladığımız veri önemli olacak. Verinin yeterliliği için belki Hoeffding Inequality benzeri bir mekanizmayı değerlendirebiliriz.

Referanslar:
- [1] https://www.al-roomi.org/multimedia/CEC_Database/CEC2008/CEC2008_TechnicalReport.pdf (Daha akademik temelleri sağlam olan bir kaynak ile değiştirebiliriz bunu. Şimdilik fikir vermesi açısından başvurulabilir.)
- [2] https://www.mdpi.com/2306-5729/7/4/46 

[2]'de 30 tane benchmark verilmiş, aslında [1]'dekileri de kapsıyor gibi. Bu yazılanların hepsini yapmak zorunda değiliz. Bunların sınıflandırılması ve özellikleri ile ilgili eklemeler gelecek.


## Matematik Altyapı Açısından Sınıflandırmalar

Problem Seti:
- Constraint Satisfaction Problem
- Design Optimization / Bayesian Optimization
- Mixed Integer Optimization
- ...

Model Geliştirmeleri:
- Composite Kernels (Şu an uygulanıyor, belki çeşitlendirilebilir.)
- Mixture of Expert Models
- GPR with Deep Kernels
- Kernel Dimension Reduction
- Bayesian Neural Networks
- ...

Uygulama Benchmarkları:
- Diferansiyel oyunlarda intikal alanı ve etkili alan kestirim uygulaması
    - Havacılık uygulaması (AIAA SciTech 2026 / RAST 2026)
    - Robotik uygulaması (IROS 2026 / ACC 2026)
- ...

Açık kaynak veri seti için literatürde makine öğrenmesi makalelerinde ele alınan ve "zorlayıcı" olarak görülen problemler incelenebilir.

## Muhtemel Konferanslar ve Tarihleri

| Kısaltması   | Gönderim Tarihi  | Konferans Tarihi     | Konu  |            Konum          |
|--------------|----------|-----------------|-------|---------------------------|
| AIAA SciTech | 05/2026  | 01/2027         | -     | USA, FL, Orlando          |
| AAAI         | 08/2026  | 03/2027         | -     | EA, Singapore             |
| IEEE ACC     | 09/2025  | 06/2026         | -     | USA, LA, New Orleans      |
| IEEE ICRA    | 09/2025  | 05/2026         | -     | EU, AUS, Vienna           |
| ICLR         | 09/2025  | 04/2026         | -     | SA, BRA, Rio de Janeiro   |
| ECC          | 11/2025  | 07/2026         | -     | EU, Iceland, Reykjavik    |
| L4DC         | 12/2025  | 07/2026         | -     | USA, CA, Los Angeles      |
| ICML         | 02/2026  | 07/2026         | -     | EA, Korea, Seoul          |
| IEEE CDC     | 03/2026  | 12/2026         | -     | USA, HI, Honolulu         |
| IEEE IROS    | 03/2026  | 10/2026         | -     | USA, PA, Pittsburgh       |
| ECAI         | 04/2026  | 10/2026         | -     | ??, ??, ??                |
| NIPS         | 05/2026  | 12/2026         | -     | ??, ??, ??                |
| RAST         | 02/2026  | 05/2026         | -     | TR, İstanbul              |

```
cd existing_repo
git remote add origin https://gitlab.com/kocrs_ml/ml_autogpr.git
git branch -M main
git push -uf origin main
```

