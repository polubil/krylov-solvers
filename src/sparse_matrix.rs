use std::fmt::{Display, Formatter};
use std::ops::Mul;
use std::{fs, str::FromStr};

use crate::src::FromFile;
use crate::src::vector::Vector;

pub static mut EPS: f64 = 0.00;
pub static mut MAX_ITER: usize = 0;

fn fill_vec<T>(str: &str) -> Vec<T>
where
    T: FromStr,
    T::Err: std::fmt::Debug,
{
    Vec::from_iter(
        str.split_whitespace()
            .into_iter()
            .map(|x| x.parse::<T>().unwrap()),
    )
}

pub struct SparseMatrix {
    pub(crate) di: Vec<f64>,
    pub(crate) ig: Vec<usize>,
    pub(crate) jg: Vec<usize>,
    pub(crate) ggl: Vec<f64>,
    pub(crate) ggu: Vec<f64>,
    pub(crate) n: usize,
}

impl FromFile for SparseMatrix {
    fn from_files(dir_with_files: String) -> Result<SparseMatrix, Box<dyn std::error::Error>> {
        let dir_base = dir_with_files.trim().to_owned();

        let kuslau = fs::read_to_string(dir_with_files.trim().to_owned() + "/kuslau.txt")?;
        let kuslau_parts: Vec<&str> = kuslau.split_whitespace().collect();

        let n: usize = kuslau_parts[0].trim().parse()?;
        unsafe {
            MAX_ITER = kuslau_parts[1].trim().parse()?;
            EPS = kuslau_parts[2].trim().parse()?;
        };

        let mat = SparseMatrix {
            di: fill_vec(&fs::read_to_string((&dir_base).to_owned() + "/di.txt").unwrap()),
            ig: fill_vec(&fs::read_to_string((&dir_base).to_owned() + "/ig.txt").unwrap()),
            jg: fill_vec(&fs::read_to_string((&dir_base).to_owned() + "/jg.txt").unwrap()),
            ggl: fill_vec(&fs::read_to_string((&dir_base).to_owned() + "/ggl.txt").unwrap()),
            ggu: fill_vec(&fs::read_to_string((&dir_base).to_owned() + "/ggu.txt").unwrap()),
            n: n,
        };

        Ok(mat)
    }
}

/// матрица A
/// задается в разреженном строчном формате в следующих текстовых файлах (разделителями записей служат пробелы или концы строк):
/// файл kuslau – N – размерность матрицы, maxiter – максимальное количество итераций,
///  – величина требуемой относительной невязки;
/// файл ig – указатели начала строк;
/// файл jg – номера столбцов внедиагональных элементов заданного
/// треугольника матрицы;
/// файл ggl – внедиагональные элементы нижнего треугольника
/// матрицы;
/// 23
/// файл ggu – внедиагональные элементы верхнего треугольника
/// матрицы (для симметричной матрицы задаѐтся только один файл
/// gg);
/// файл di – диагональные элементы матрицы;
/// файл pr – вектор правой части;
impl Display for SparseMatrix {
    fn fmt(&self, f: &mut Formatter<'_>) -> Result<(), std::fmt::Error> {
        for i in 0..self.n {
            for j in 0..self.n {
                let e = if i == j {
                    self.di[i]
                } else if i < j {
                    (self.ig[j]..self.ig[j + 1])
                        .find(|&k| self.jg[k] == i)
                        .map(|k| self.ggu[k])
                        .unwrap_or(0.0)
                } else {
                    (self.ig[i]..self.ig[i + 1])
                        .find(|&k| self.jg[k] == j)
                        .map(|k| self.ggl[k])
                        .unwrap_or(0.0)
                };

                write!(f, "{:10.14} ", e)?;
            }

            writeln!(f)?;
        }

        Ok(())
    }
}

impl Mul<Vector> for &SparseMatrix {
    type Output = Vector;
    fn mul(self, v: Vector) -> Vector {
        let mut y = vec![0.0; self.n];

        for i in 0..self.n {
            y[i] += self.di[i] * v.v[i];

            // Внедиагональные элементы
            for k in self.ig[i]..self.ig[i + 1] {
                let j = self.jg[k];

                // Нижний треугольник
                y[i] += self.ggl[k] * v.v[j];

                // Верхний треугольник
                y[j] += self.ggu[k] * v.v[i];
            }
        }

        Vector { v: y, n: self.n }
    }
}

impl Mul<&Vector> for &SparseMatrix {
    type Output = Vector;
    fn mul(self, v: &Vector) -> Vector {
        let mut y = vec![0.0; self.n];

        for i in 0..self.n {
            y[i] += self.di[i] * v.v[i];

            // Внедиагональные элементы
            for k in self.ig[i]..self.ig[i + 1] {
                let j = self.jg[k];

                // Нижний треугольник
                y[i] += self.ggl[k] * v.v[j];

                // Верхний треугольник
                y[j] += self.ggu[k] * v.v[i];
            }
        }

        Vector { v: y, n: self.n }
    }
}

impl Clone for SparseMatrix {
    fn clone(&self) -> SparseMatrix {
        SparseMatrix {
            di: self.di.clone(),
            ig: self.ig.clone(),
            jg: self.jg.clone(),
            ggl: self.ggl.clone(),
            ggu: self.ggu.clone(),
            n: self.n.clone(),
        }
    }
}

impl SparseMatrix {

    pub fn apply_b(a: &SparseMatrix, lu: &SparseMatrix, v: &Vector) -> Vector {
        let t = lu.solve_u(v);
        let t = a * &t;
        let t = lu.solve_l(&t);
        let t = lu.solve_lt(&t);
        let t = a.mul_transpose(&t);
        lu.solve_ut(&t)
    }

    pub fn transform_rhs(a: &SparseMatrix, lu: &SparseMatrix, f: &Vector) -> Vector {
        let t = lu.solve_l(f);
        let t = lu.solve_lt(&t);
        let t = a.mul_transpose(&t);
        lu.solve_ut(&t)
    }

    pub fn ilu0_in_place(&mut self) -> Result<(), String> {
        let n = self.n;
        let nnz = self.jg.len();

        if self.ig.len() != n + 1
            || self.ig[0] != 0
            || self.ig[n] != nnz
            || self.ig.windows(2).any(|w| w[0] > w[1])
            || self.di.len() != n
            || self.ggl.len() != nnz
            || self.ggu.len() != nnz
        {
            return Err("Invalid sparse matrix format".into());
        }

        for i in 0..n {
            for p in self.ig[i]..self.ig[i + 1] {
                let j = self.jg[p];

                if j >= i {
                    return Err(format!("Invalid jg index: row={i}, col={j}"));
                }

                if p > self.ig[i] && self.jg[p - 1] >= j {
                    return Err("jg must be sorted and unique".into());
                }
            }
        }

        for i in 0..n {
            for p in self.ig[i]..self.ig[i + 1] {
                let j = self.jg[p];

                let mut lower = self.ggl[p];
                let mut upper = self.ggu[p];

                let mut qi = self.ig[i];
                let mut qj = self.ig[j];

                // Пересечение портретов строк i и j
                while qi < p && qj < self.ig[j + 1] {
                    let ki = self.jg[qi];
                    let kj = self.jg[qj];

                    if ki == kj {
                        lower -= self.ggl[qi] * self.ggu[qj];
                        upper -= self.ggl[qj] * self.ggu[qi];

                        qi += 1;
                        qj += 1;
                    } else if ki < kj {
                        qi += 1;
                    } else {
                        qj += 1;
                    }
                }

                let pivot = self.di[j];

                if !pivot.is_finite() || pivot == 0.0 {
                    return Err(format!("Invalid pivot at row {j}"));
                }

                self.ggl[p] = lower;
                self.ggu[p] = upper / pivot;
            }

            // Диагональный элемент L
            for p in self.ig[i]..self.ig[i + 1] {
                self.di[i] -= self.ggl[p] * self.ggu[p];
            }

            if !self.di[i].is_finite() || self.di[i] == 0.0 {
                return Err(format!("Invalid pivot at row {i}"));
            }
        }

        Ok(())
    }

    // L * x = b
    pub fn solve_l(&self, b: &Vector) -> Vector {
        assert_eq!(self.n, b.n);

        let mut x = b.v.clone();

        for i in 0..self.n {
            for p in self.ig[i]..self.ig[i + 1] {
                let j = self.jg[p];
                x[i] -= self.ggl[p] * x[j];
            }

            x[i] /= self.di[i];
        }

        Vector { v: x, n: self.n }
    }

    // U * x = b, диагональ U равна 1
    pub fn solve_u(&self, b: &Vector) -> Vector {
        assert_eq!(self.n, b.n);

        let mut x = b.v.clone();

        for i in (0..self.n).rev() {
            for p in self.ig[i]..self.ig[i + 1] {
                let j = self.jg[p];
                x[j] -= self.ggu[p] * x[i];
            }
        }

        Vector { v: x, n: self.n }
    }


    // L^T * x = b
    pub fn solve_lt(&self, b: &Vector) -> Vector {
        assert_eq!(self.n, b.n);

        let mut x = b.v.clone();

        for i in (0..self.n).rev() {
            x[i] /= self.di[i];

            for p in self.ig[i]..self.ig[i + 1] {
                let j = self.jg[p];
                x[j] -= self.ggl[p] * x[i];
            }
        }

        Vector { v: x, n: self.n }
    }

    // U^T * x = b
    pub fn solve_ut(&self, b: &Vector) -> Vector {
        assert_eq!(self.n, b.n);

        let mut x = b.v.clone();

        for i in 0..self.n {
            for p in self.ig[i]..self.ig[i + 1] {
                let j = self.jg[p];
                x[i] -= self.ggu[p] * x[j];
            }
        }

        Vector { v: x, n: self.n }
    }


    pub fn mul_transpose(&self, v: &Vector) -> Vector {
        assert_eq!(self.n, v.n);
        let mut result = vec![0.0; self.n];

        for i in 0..self.n {
            result[i] += self.di[i] * v.v[i];

            for k in self.ig[i]..self.ig[i + 1] {
                let j = self.jg[k];

                result[i] += self.ggu[k] * v.v[j];
                result[j] += self.ggl[k] * v.v[i];
            }
        }

        Vector {
            v: result,
            n: self.n,
        }
    }
}
