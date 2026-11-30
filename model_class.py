import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

class Model:

    distributions = {
        "normal": stats.norm,
        "lognormal": stats.lognorm,
        "t": stats.t,
        "pareto": stats.pareto,
        "gamma": stats.gamma,
        "weibull": stats.weibull_min,
        "laplace": stats.laplace,
        "cauchy": stats.cauchy,
        "gpareto": stats.genpareto,
        "chi2": stats.chi2
    }

    def __init__(self, data, distribution="normal", n_sim=500):
        #Datos que se pasan para crear la clase
        self.data = data
        self.name = self.data.name
        self.data = np.asarray(self.data, dtype=float)
        self.data = self.data[np.isfinite(self.data)]
        self.distribution = distribution.lower()
        self.n_sim = n_sim

        self.n = len(self.data)
        self.model = self.distributions[self.distribution]
        self.params = self.model.fit(self.data)
        self.fitted = self.model(*self.params)
        self.p = (np.arange(1, self.n + 1) - 0.5) / self.n

    def simulate(self):
        rng = np.random.default_rng(24129)

        samples = self.fitted.rvs(size=(self.n_sim, self.n),random_state=rng)

        samples = np.sort(samples, axis=1)

        inf = np.quantile(samples, 0.025, axis=0)
        sup = np.quantile(samples, 0.975, axis=0)

        return inf, sup

    def theoretical_quantiles(self):
        return self.fitted.ppf(self.p)

    def count_test(self):

        rng = np.random.default_rng(24129)

        # Simulaciones para construir la banda
        samples = self.fitted.rvs(
            size=(self.n_sim, self.n),
            random_state=rng
        )

        samples = np.sort(samples, axis=1)

        inf = np.quantile(samples, 0.025, axis=0)
        sup = np.quantile(samples, 0.975, axis=0)

        # Conteo observado
        obs = np.sort(self.data)

        fuera_obs = (obs < inf) | (obs > sup)
        conteo_obs = np.sum(fuera_obs)

        # Simulaciones independientes para evaluar el conteo
        samples_test = self.fitted.rvs(
            size=(self.n_sim, self.n),
            random_state=rng
        )

        samples_test = np.sort(samples_test, axis=1)

        fuera_sim = (
            (samples_test < inf) |
            (samples_test > sup)
        )

        conteos_sim = np.sum(fuera_sim, axis=1)

        # Conteo esperado por azar
        esperado = np.mean(conteos_sim)

        # Valor p del conteo
        p_value = (
            np.sum(conteos_sim >= conteo_obs) + 1
        ) / (self.n_sim + 1)

        return conteo_obs, esperado, p_value

    def qqplot(self, label=None, ax=None ):

        if label is None:
            label = self.name

        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 6))

        inf, sup = self.simulate()

        teo = self.theoretical_quantiles()
        obs = np.sort(self.data)

        # Identificar puntos fuera de la banda
        fuera = (obs < inf) | (obs > sup)
        n_fuera = np.sum(fuera)
        porcentaje = 100 * n_fuera / self.n

        # Banda de azar
        ax.fill_between(
            teo, inf, sup,
            alpha=0.25,
            label="Banda de azar 95%"
        )

        # Cuantiles observados dentro de la banda
        ax.scatter(
            teo[~fuera], obs[~fuera],
            s=15,
            label=label
        )

        # Cuantiles observados fuera de la banda
        ax.scatter(
            teo[fuera], obs[fuera],
            s=30,
            color="red",
            marker="x",
            label=f"Fuera: {n_fuera}/{self.n} ({porcentaje:.1f}%)",
            zorder=5
        )

        # Diagonal de referencia
        ax.plot(
            teo, teo,
            "r--",
            label="Referencia teórica"
        )

        ax.set(
            title=f"Q-Q Plot de {self.name} ({self.distribution})",
            xlabel="Cuantiles teóricos",
            ylabel="Cuantiles observados"
        )

        ax.legend()
        ax.grid(alpha=0.3)

        return ax

    def histogram(self, bins=30, ax=None, label=None):

        if label is None:
            label = self.name

        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 6))

        # Estadísticos descriptivos
        media = np.mean(self.data)
        mediana = np.median(self.data)
        std = np.std(self.data, ddof=1)
        q1, q3 = np.percentile(self.data, [25, 75])
        iqr = q3 - q1
        minimo = np.min(self.data)
        maximo = np.max(self.data)

        # Histograma
        counts, edges, patches = ax.hist(
            self.data,
            bins=bins,
            color="#243B53",
            alpha=0.7,
            edgecolor="white",
            label=label
        )

        # Moda: intervalo con mayor frecuencia
        idx_moda = np.argmax(counts)
        patches[idx_moda].set_facecolor("#FF5A36")
        patches[idx_moda].set_alpha(1)

        # Media
        ax.axvline(
            media,
            color="red",
            linestyle="-",
            linewidth=2,
            label=f"Media: {media:.2f}"
        )

        # Mediana
        ax.axvline(
            mediana,
            color="green",
            linestyle="--",
            linewidth=2,
            label=f"Mediana: {mediana:.2f}"
        )

        # Media ± 1 desviación estándar
        for signo in [-1, 1]:
            ax.axvline(
                media + signo * std,
                color="orange",
                linestyle=":",
                linewidth=1.5,
                label=f"Media ± 1σ" if signo == -1 else None
            )

        # Media ± 2 desviaciones estándar
        for signo in [-1, 1]:
            ax.axvline(
                media + signo * 2 * std,
                color="purple",
                linestyle="-.",
                linewidth=1.5,
                label=f"Media ± 2σ" if signo == -1 else None
            )

        # Barra modal en la leyenda
        patches[idx_moda].set_label(
            f"Clase modal: [{edges[idx_moda]:.2f}, "
            f"{edges[idx_moda + 1]:.2f})"
        )

        ax.set(
            title=f"Histograma de {self.name}",
            xlabel=self.name,
            ylabel="Frecuencia"
        )

        ax.legend()
        ax.grid(alpha=0.3, axis="y")

        return ax, (media, mediana, std, iqr, minimo, maximo)


class Regression:

    def __init__(self, df, xcol, ycol, var_config):

        # Datos de entrada
        self.df = df.copy()
        self.xcol = xcol
        self.ycol = ycol

        # Propiedades gráficas
        self.xcolor, self.xlinestyle, self.xlabel = var_config[xcol]
        self.ycolor, self.ylinestyle, self.ylabel = var_config[ycol]

        # Preparación de los datos
        self._prepare_data()

        # Ajuste de la regresión
        self._fit()

        # Cálculo de estadísticos
        self._calculate_stats()

    ## Metodos internos

    def _prepare_data(self):

        # Eliminar observaciones con valores faltantes
        self.df = self.df.dropna(subset=[self.xcol, self.ycol])

        # Extraer las variables como arreglos de NumPy
        self.x = self.df[self.xcol].to_numpy()
        self.y = self.df[self.ycol].to_numpy()

        # Número de observaciones
        self.n = len(self.x)

        # Validaciones
        if self.n < 3:
            raise ValueError("Se requieren al menos 3 observaciones.")

        if np.ptp(self.x) == 0:
            raise ValueError("La variable independiente es constante.")

        if np.ptp(self.y) == 0:
            raise ValueError("La variable dependiente es constante.")

    def _fit(self):

        # Ajuste de la regresión lineal
        self.result = stats.linregress(self.x, self.y)

        # Parámetros estimados
        self.pendiente = self.result.slope
        self.intercepto = self.result.intercept

        # Correlación y coeficiente de determinación
        self.r = self.result.rvalue
        self.r2 = self.r ** 2

        # Inferencia estadística
        self.pvalue = self.result.pvalue
        self.stderr = self.result.stderr
        self.intercept_stderr = self.result.intercept_stderr

        # Valores estimados y residuales
        self.ajuste = self.predict(self.x)
        self.residuos = self.y - self.ajuste

    def _calculate_stats(self):

        # Sumas de cuadrados
        self.sse = np.sum(self.residuos ** 2)
        self.sst = np.sum((self.y - self.y.mean()) ** 2)
        self.ssr = np.sum((self.ajuste - self.y.mean()) ** 2)

        # Medidas de error
        self.mse = self.sse / self.n
        self.rmse = np.sqrt(self.mse)
        self.mae = np.mean(np.abs(self.residuos))

        # Varianza y error estándar residual
        self.residual_var = self.sse / (self.n - 2)
        self.residual_se = np.sqrt(self.residual_var)

        # Estadísticos descriptivos de los residuales
        self.residual_mean = np.mean(self.residuos)
        self.residual_median = np.median(self.residuos)
        self.residual_std = np.std(self.residuos, ddof=1)
        self.residual_iqr = stats.iqr(self.residuos)
        self.residual_min = np.min(self.residuos)
        self.residual_max = np.max(self.residuos)

    ## Metodos publicos

    def predict(self, x):

        x = np.asarray(x)

        return self.intercepto + self.pendiente * x

    def get_stats(self):

        return pd.Series({
            # Información general
            "n": self.n,

            # Parámetros estimados
            "pendiente": self.pendiente,
            "intercepto": self.intercepto,

            # Medidas de asociación y ajuste
            "r": self.r,
            "r2": self.r2,

            # Inferencia estadística
            "pvalue": self.pvalue,
            "stderr": self.stderr,
            "intercept_stderr": self.intercept_stderr,

            # Sumas de cuadrados
            "sse": self.sse,
            "sst": self.sst,
            "ssr": self.ssr,

            # Medidas de error
            "mse": self.mse,
            "rmse": self.rmse,
            "mae": self.mae,

            # Estadísticos de los residuales
            "residual_var": self.residual_var,
            "residual_se": self.residual_se,
            "residual_mean": self.residual_mean,
            "residual_median": self.residual_median,
            "residual_std": self.residual_std,
            "residual_iqr": self.residual_iqr,
            "residual_min": self.residual_min,
            "residual_max": self.residual_max

        }, name=f"{self.xcol} vs {self.ycol}")

    def get_residuals(self):

        df = self.df[[self.xcol, self.ycol]].copy()

        if "Date" in self.df.columns:
            df.insert(0, "Date", self.df["Date"])

        df["Fitted"] = self.ajuste
        df["Residual"] = self.residuos
        df["Residual_squared"] = self.residuos ** 2
        df["Residual_absolute"] = np.abs(self.residuos)

        return df

    ## Metodos graficos 

    def plot_scatter(self, ax=None, color=None, label=None,
                     s=14, alpha=0.75):

        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 6))

        if color is None:
            color = self.ycolor

        ax.scatter(
            self.x,
            self.y,
            c=color,
            s=s,
            alpha=alpha,
            label=label
        )

        ax.set(
            xlabel=self.xlabel,
            ylabel=self.ylabel,
            title="Diagrama de dispersión"
        )

        if label is not None:
            ax.legend()

        return ax

    def plot_regression(self, ax=None, color=None, label=None,
                        regression_color="#E69F00",
                        residual_color="#6A3D9A",
                        show_residuals=True,
                        show_equation=True,
                        s=14, alpha=0.75):

        ax = self.plot_scatter(
            ax=ax,
            color=color,
            label=label,
            s=s,
            alpha=alpha
        )

        # Líneas verticales de los residuales
        if show_residuals:
            ax.vlines(
                self.x,
                self.y,
                self.ajuste,
                color=residual_color,
                alpha=0.35,
                linewidth=0.6
            )

        # Ordenar las observaciones
        orden = np.argsort(self.x)

        # Recta de regresión
        ax.plot(
            self.x[orden],
            self.ajuste[orden],
            color=regression_color,
            linewidth=1.8,
            label="Regresión lineal"
        )

        # Ecuación y coeficiente de determinación
        if show_equation:
            ecuacion = (
                f"ŷ = {self.intercepto:.4f} "
                f"{self.pendiente:+.4f}x\n"
                f"$R^2$ = {self.r2:.4f}\n"
                f"r = {self.r:.4f}\n"
                f"n = {self.n}"
            )

            ax.text(
                0.03, 0.97,
                ecuacion,
                transform=ax.transAxes,
                verticalalignment="top",
                bbox=dict(
                    facecolor="white",
                    edgecolor="gray",
                    alpha=0.8
                )
            )

        ax.set_title("Regresión lineal")
        ax.legend()

        return ax

    def plot_residuals(self, ax=None, color="#6A3D9A",
                       label=None, s=14, alpha=0.75):

        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 6))

        ax.scatter(
            self.x,
            self.residuos,
            c=color,
            s=s,
            alpha=alpha,
            label=label
        )

        ax.axhline(
            0,
            color="black",
            linestyle="--",
            linewidth=1.3
        )

        ax.set(
            xlabel=self.xlabel,
            ylabel="Residual",
            title="Análisis de residuales"
        )

        if label is not None:
            ax.legend()

        return ax

    def plot_residuals_time(self, ax=None, color="#6A3D9A",
                            linestyle="solid", alpha=0.75):

        if "Date" not in self.df.columns:
            raise ValueError("El DataFrame no contiene la columna Date.")

        if ax is None:
            fig, ax = plt.subplots(figsize=(12, 5))

        fechas = pd.to_datetime(self.df["Date"])
        orden = np.argsort(fechas.to_numpy())

        ax.plot(
            fechas.to_numpy()[orden],
            self.residuos[orden],
            color=color,
            linestyle=linestyle,
            alpha=alpha
        )

        ax.axhline(
            0,
            color="black",
            linestyle="--",
            linewidth=1.3
        )

        ax.set(
            xlabel="Fecha",
            ylabel="Residual",
            title="Evolución temporal de los residuales"
        )

        return ax

    def plot_combined(self, figsize=(14, 6),
                      color=None, show_residuals=True,
                      show_equation=True, vertical=False):

        if vertical:
            fig, axs = plt.subplots(2, 1, figsize=figsize)
        else:
            fig, axs = plt.subplots(1, 2, figsize=figsize)

        self.plot_regression(
            ax=axs[0],
            color=color,
            show_residuals=show_residuals,
            show_equation=show_equation
        )

        self.plot_residuals(
            ax=axs[1]
        )

        fig.tight_layout()

        return fig, axs
