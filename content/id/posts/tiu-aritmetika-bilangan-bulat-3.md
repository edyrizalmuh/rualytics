+++
date = '2026-12-10T06:00:00+08:00'
draft = false
title = 'Soal Latihan TIU: Aritmetika Bilangan Bulat (3)'
# translationKey = "unsupervised-and-reinforcement-learning"
languages = 'id'
tags = ['aritmetika', 'bilangan-bulat']
# featuredImage = "images/thumbnail-pivot-table.png"
# featuredImagePreview = "images/thumbnail-pivot-table.png"
series = ['TIU: Aritmetika Bilangan Bulat']
weight = 29
categories = ['Aritmetika']
description = "*"
summary = ""
seo_description = "Soal Latihan TIU gratis dan jawabannya: Aritmetika Bilangan Bulat bagian 3"
+++

<!--more-->

### Soal 1

**Soal:**  
$$\frac{1}{1 \times 2} + \frac{1}{2 \times 3} + \frac{1}{3 \times 4} + \frac{1}{4 \times 5} = \cdots$$

**Pilihan Jawaban:**
- **A.** \dfrac{3}{5}
- **B.** \dfrac{4}{5}
- **C.** \dfrac{2}{5}
- **D.** \dfrac{1}{5}
- **E.** \dfrac{5}{6}

> [!SUCCESS]- Kunci Jawaban
> **B** (\dfrac{4}{5})

> [!INFO]- Penjelasan Singkat
> $$\frac{1}{n(n+1)} = \frac{1}{n} - \frac{1}{n+1}$$

> [!NOTE]- Penjelasan Lengkap
> Setiap suku dalam penjumlahan ini dapat dipecah menggunakan sifat teleskopik. Sifat yang digunakan adalah: $$\frac{1}{n(n+1)} = \frac{1}{n} - \frac{1}{n+1}$$<ol><li>Terapkan sifat ini pada setiap suku: $$\begin{aligned} &\frac{1}{1 \times 2} + \frac{1}{2 \times 3} + \frac{1}{3 \times 4} + \frac{1}{4 \times 5} \\ =& \left(\frac{1}{1} - \frac{1}{2}\right) + \left(\frac{1}{2} - \frac{1}{3}\right) + \left(\frac{1}{3} - \frac{1}{4}\right) + \left(\frac{1}{4} - \frac{1}{5}\right) \\ =& \frac{1}{1} + \left( \frac{1}{2} - \frac{1}{2}\right) + \left( \frac{1}{3} - \frac{1}{3}\right) + \left( \frac{1}{4} - \frac{1}{4} \right) - \frac{1}{5}\end{aligned}$$</li><li>Suku-suku tengah saling menghapus (telescoping), menyisakan suku pertama dan suku terakhir saja: $$\begin{aligned} &\frac{1}{1} + \cancel{\left( \frac{1}{2} - \frac{1}{2}\right)} + \cancel{\left( \frac{1}{3} - \frac{1}{3}\right)} + \cancel{\left( \frac{1}{4} - \frac{1}{4} \right)} - \frac{1}{5} \\ =&\frac{1}{1} - \frac{1}{5} \\ =&\frac{5}{5} - \frac{1}{5} \\ =&\frac{4}{5}\end{aligned}$$</li></ol>

---

### Soal 2

**Soal:**  
$$863^2 - 862 \times 864 = \cdots$$

**Pilihan Jawaban:**
- **A.** 3
- **B.** 2
- **C.** -1
- **D.** 0
- **E.** 1

> [!SUCCESS]- Kunci Jawaban
> **E** (1)

> [!INFO]- Penjelasan Singkat
> $$n^2 - (n-1)(n+1) = 1$$

> [!NOTE]- Penjelasan Lengkap
> Perhatikan bahwa $862 = 863 - 1$ dan $864 = 863 + 1$. Ini merupakan kasus khusus identitas selisih kuadrat. Sifat yang digunakan adalah: $$n^2 - (n-1)(n+1) = 1$$<ol><li>Misalkan $n = 863$, maka: $$\begin{aligned} &863^2 - 862 \times 864 \\ =&n^2 - (n-1)(n+1)\end{aligned}$$</li><li>Sifat ini berlaku untuk semua nilai $n$ karena: $$\begin{aligned} &n^2 - (n-1)(n+1) \\ =&n^2 - (n^2 - 1) \\ =&1\end{aligned}$$Artinya, jika Anda mendapatkan soal semacam ini, berapapun nilai $n$ pada soal maka jawabannya adalah $1$.</li></ol>

---

### Soal 3

**Soal:**  
$$672^2 - 328^2 = \cdots$$

**Pilihan Jawaban:**
- **A.** 34.400
- **B.** 344.000
- **C.** 3.440
- **D.** 3.440.000
- **E.** 344.400

> [!SUCCESS]- Kunci Jawaban
> **B** (344.000)

> [!INFO]- Penjelasan Singkat
> $$a^2 - b^2 = (a+b)(a-b)$$

> [!NOTE]- Penjelasan Lengkap
> Perhatikan bahwa soal ini merupakan selisih dua kuadrat. Sifat yang digunakan adalah: $$a^2 - b^2 = (a+b)(a-b)$$<ol><li>Misalkan $a = 672$ dan $b = 328$, maka: $$\begin{aligned} &672^2 - 328^2 \\ =&(672 + 328)(672 - 328)\end{aligned}$$</li><li>Perhatikan bahwa $a + b = 672 + 328 = 1.000$ dan $a - b = 672 - 328 = 344$, sehingga: $$1.000 \times 344 =344.000$$<details><summary>Tips</summary>Untuk perkalian dengan angka 0, Anda cukup hitung berapa angka 0 yang ada di belakangnya, kemudian kalikan angka selain 0. Dalam hal ini, $1.\colorbox{#E1F5EE}{000} \times 344 = 344.\colorbox{#E1F5EE}{000}$</details></li></ol>

---

### Soal 4

**Soal:**  
$$369^2 + 2 \times 369 \times 631 + 631^2 = \cdots$$

**Pilihan Jawaban:**
- **A.** 100.000
- **B.** 1.000.000
- **C.** 10.000
- **D.** 10.000.000
- **E.** 100.000.000

> [!SUCCESS]- Kunci Jawaban
> **B** (1.000.000)

> [!INFO]- Penjelasan Singkat
> $$a^2 + 2ab + b^2 = (a+b)^2$$

> [!NOTE]- Penjelasan Lengkap
> Perhatikan bahwa bentuk ini merupakan ekspansi kuadrat sempurna. Sifat yang digunakan adalah: $$a^2 + 2ab + b^2 = (a+b)^2$$<ol><li>Misalkan $a = 369$ dan $b = 631$, maka: $$\begin{aligned} &369^2 + 2 \times 369 \times 631 + 631^2 \\ =&a^2 + 2ab + b^2 \\ =&(a + b)^2\end{aligned}$$</li><li>Perhatikan bahwa $a + b = 369 + 631 = 1.000$, sehingga: $$\begin{aligned} &(369 + 631)^2 \\ =&1.000^2 \\ =&1.000.000\end{aligned}$$<details><summary>Tips</summary>Untuk perkalian dengan angka 0, Anda cukup hitung berapa angka 0 yang ada di belakangnya, kemudian kalikan angka selain 0. Dalam hal ini, $1.\colorbox{#E1F5EE}{000}^2 = 1.\colorbox{#E1F5EE}{000} \times 1.\colorbox{#E1F5EE}{000} = 1.\colorbox{#E1F5EE}{000.000}$</details></li></ol>

---

### Soal 5

**Soal:**  
$$3.712 \times 3.714 - 3.711 \times 3.715 = \cdots$$

**Pilihan Jawaban:**
- **A.** -3
- **B.** -2
- **C.** 0
- **D.** 2
- **E.** 3

> [!SUCCESS]- Kunci Jawaban
> **D** (2)

> [!INFO]- Penjelasan Singkat
> $$n(n+2) - (n-1)(n+3) = 3$$

> [!NOTE]- Penjelasan Lengkap
> Misalkan $n = 3.712$, maka $3.711 = n-1$, $3.714 = n+2$, dan $3.715 = n+3$. Sifat yang digunakan adalah pola aritmetika teleskopik: $$n(n+2) - (n-1)(n+3)$$<ol><li>Ekspansi masing-masing suku: $$\begin{aligned} n(n+2) &= n^2 + 2n \\ (n-1)(n+3) &= n^2 + 2n - 3\end{aligned}$$</li><li>Hitung selisihnya: $$\begin{aligned} &n(n+2) - (n-1)(n+3) \\ =&(n^2 + 2n) - (n^2 + 2n - 3) \\ =&3\end{aligned}$$ Jadi, $3.712 \times 3.714 - 3.711 \times 3.715 = 3$.</li></ol>

---
