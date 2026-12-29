"""
ISR Graph Guard v4.6 — deterministic anomaly detector.

Minimal guard (reconstructed). Full version included FastAPI/connector/
dispatcher; this minimal version keeps only the core ISRGraphGuard class
needed for SMD evaluation and CircuitBreaker wrapper.
"""
import numpy as np
from scipy.sparse import csr_matrix


class ISRGraphGuard:
    def __init__(
        self,
        modos_nodos,
        adj_matrix=None,
        umbral_vecinos_contam=2,
        t_ancla=200,
        W_L=8,
        q_L=0.98,
        q_R=0.98,
        margen_L=1.15,
        margen_R_base=1.30,
        margen_R_ia=1.60,
        racha_histeresis=12,
        racha_choque=4,
        K_sanacion=20,
        factor_enfriamiento=0.85,
        max_reincidencias=2,
        alpha_deriva=0.008,
        eps_piso=1e-4
    ):
        self.N = len(modos_nodos)
        self.t_ancla = t_ancla
        self.W_L = W_L
        self.q_L = q_L
        self.q_R = q_R
        self.margen_L = margen_L
        self.margen_R_base = margen_R_base
        self.margen_R_ia = margen_R_ia
        self.racha_hist_max = racha_histeresis
        self.racha_choque_max = racha_choque
        self.K_sanacion = K_sanacion
        self.factor_enfriamiento = factor_enfriamiento
        self.max_reincidencias = max_reincidencias
        self.alpha_deriva_paso = alpha_deriva * 10.0
        self.umbral_vecinos = umbral_vecinos_contam
        self.eps_piso = eps_piso

        if adj_matrix is not None:
            if adj_matrix.shape != (self.N, self.N):
                raise ValueError(f"La matriz de adyacencia debe ser ({self.N}, {self.N})")
            adj_csr = adj_matrix.tocsr().copy()
            adj_csr.setdiag(0)
            adj_csr.eliminate_zeros()
            self.adj_matrix = (adj_csr > 0).astype(np.int32)
        else:
            self.adj_matrix = csr_matrix((self.N, self.N), dtype=np.int32)

        modos_arr = np.asarray(modos_nodos)
        self.mask_entropia = (modos_arr == "entropia")
        self.mask_disipativo = (modos_arr == "disipativo")
        self.mask_desviacion = (modos_arr == "desviacion")

        if not np.all(self.mask_entropia | self.mask_disipativo | self.mask_desviacion):
            raise ValueError("Modos permitidos: 'entropia', 'disipativo', 'desviacion'")

        self.tick = 0
        self.calibrado = False
        self._buf_cal = np.empty((t_ancla, self.N), dtype=np.float64)

        self.ref_base = np.zeros(self.N, dtype=np.float64)
        self.escala_norm = np.ones(self.N, dtype=np.float64)
        self.U_L = None
        self.U_R = None

        self.ring_E = np.zeros((W_L, self.N), dtype=np.float64)
        self.suma_E = np.zeros(self.N, dtype=np.float64)
        self.ring_ptr = 0

        self.racha_L = np.zeros(self.N, dtype=np.int32)
        self.racha_R = np.zeros(self.N, dtype=np.int32)
        self.racha_sana = np.zeros(self.N, dtype=np.int32)
        self.aislados = np.zeros(self.N, dtype=bool)
        self.bloqueo_permanente = np.zeros(self.N, dtype=bool)
        self.reincidencias = np.zeros(self.N, dtype=np.int32)

    def _calcular_energia_vectorizada(self, X):
        E = np.zeros_like(X, dtype=np.float64)
        if np.any(self.mask_entropia):
            idx = self.mask_entropia
            E[..., idx] = np.abs(X[..., idx] - self.ref_base[idx]) / self.escala_norm[idx]
        if np.any(self.mask_disipativo):
            idx = self.mask_disipativo
            log_x = np.log10(np.maximum(X[..., idx], 1e-12))
            E[..., idx] = np.maximum(0.0, log_x - self.ref_base[idx])
        if np.any(self.mask_desviacion):
            idx = self.mask_desviacion
            E[..., idx] = np.maximum(0.0, X[..., idx] - self.ref_base[idx]) / self.escala_norm[idx]
        return E

    def _finalizar_calibracion(self):
        mask_mad = self.mask_entropia | self.mask_desviacion
        if np.any(mask_mad):
            med = np.median(self._buf_cal[:, mask_mad], axis=0)
            mad = np.median(np.abs(self._buf_cal[:, mask_mad] - med), axis=0)
            self.ref_base[mask_mad] = med
            self.escala_norm[mask_mad] = np.maximum(1.4826 * mad, self.eps_piso)

        if np.any(self.mask_disipativo):
            piso = np.quantile(self._buf_cal[:, self.mask_disipativo], 0.15, axis=0)
            self.ref_base[self.mask_disipativo] = np.log10(np.maximum(piso, 1e-12))

        E_cal = self._calcular_energia_vectorizada(self._buf_cal)
        csum = np.cumsum(E_cal, axis=0)
        L_cal = (csum[self.W_L:] - csum[:-self.W_L]) / self.W_L
        R_cal = np.maximum(0.0, E_cal[self.W_L:] - L_cal)

        margen_R_vec = np.full(self.N, self.margen_R_base, dtype=np.float64)
        margen_R_vec[self.mask_desviacion] = self.margen_R_ia

        self.U_L = np.quantile(L_cal, self.q_L, axis=0) * self.margen_L
        self.U_R = np.maximum(np.quantile(R_cal, self.q_R, axis=0) * margen_R_vec, 1e-5)

        self.ring_E[:] = E_cal[-self.W_L:]
        self.suma_E = np.sum(self.ring_E, axis=0)
        self._buf_cal = None
        self.calibrado = True

    def _compensar_deriva_global(self, x):
        activos = ~self.aislados
        if np.sum(self.mask_disipativo & activos) > 0.75 * np.sum(self.mask_disipativo):
            idx = self.mask_disipativo & activos
            log_x = np.log10(np.maximum(x[idx], 1e-12))
            desplazamiento = np.quantile(log_x - self.ref_base[idx], 0.15)
            if abs(desplazamiento) < 0.08:
                self.ref_base[idx] += self.alpha_deriva_paso * desplazamiento

        if np.sum(self.mask_desviacion & activos) > 0.75 * np.sum(self.mask_desviacion):
            idx = self.mask_desviacion & activos
            desplazamiento = np.median(x[idx] - self.ref_base[idx])
            if abs(desplazamiento) < 1.5 * np.median(self.escala_norm[idx]):
                self.ref_base[idx] += self.alpha_deriva_paso * desplazamiento

        if np.any(self.mask_entropia & activos):
            idx = self.mask_entropia & activos
            desplazamiento = x[idx] - self.ref_base[idx]
            if np.all(np.abs(desplazamiento) < 2.0 * self.escala_norm[idx]):
                self.ref_base[idx] += self.alpha_deriva_paso * desplazamiento

    def step(self, x_t):
        x = np.asarray(x_t, dtype=np.float64)

        if not self.calibrado:
            self._buf_cal[self.tick] = x
            self.tick += 1
            if self.tick == self.t_ancla:
                self._finalizar_calibracion()
            return {"fase": "CALIBRACION",
                    "codigos": np.zeros(self.N, dtype=np.int8),
                    "estados": np.zeros(self.N, dtype=np.int8)}

        E_raw = self._calcular_energia_vectorizada(x)
        E_clipped = np.minimum(E_raw, 2.2 * self.U_L)

        self.suma_E += (E_clipped - self.ring_E[self.ring_ptr])
        self.ring_E[self.ring_ptr] = E_clipped
        self.ring_ptr = (self.ring_ptr + 1) % self.W_L

        L_t = self.suma_E / self.W_L
        R_t = np.maximum(0.0, E_raw - L_t)

        b_L = (L_t > self.U_L)
        b_R = (R_t > self.U_R)
        C_t = b_L.astype(np.int8) + 2 * b_R.astype(np.int8)

        activos = ~self.aislados
        self.racha_L = np.where(activos & b_L, self.racha_L + 1, 0)
        self.racha_R = np.where(activos & b_R, self.racha_R + 1, 0)

        nuevos_aislados = activos & ((self.racha_L >= self.racha_hist_max) | (self.racha_R >= self.racha_choque_max))
        if np.any(nuevos_aislados):
            self.aislados[nuevos_aislados] = True
            self.racha_sana[nuevos_aislados] = 0
            self.reincidencias[nuevos_aislados] += 1
            self.bloqueo_permanente |= (self.reincidencias > self.max_reincidencias)

        elegibles = self.aislados & (~self.bloqueo_permanente) & (~nuevos_aislados)
        en_banda_segura = (C_t == 0) & (L_t <= (self.U_L * self.factor_enfriamiento))

        recaida_flapping = elegibles & (self.racha_sana >= 5) & (C_t >= 2)
        if np.any(recaida_flapping):
            self.reincidencias[recaida_flapping] += 1
            self.bloqueo_permanente |= (self.reincidencias > self.max_reincidencias)

        self.racha_sana = np.where(elegibles & en_banda_segura, self.racha_sana + 1, 0)

        nodos_sanados = elegibles & (self.racha_sana >= self.K_sanacion)
        if np.any(nodos_sanados):
            self.aislados[nodos_sanados] = False
            self.racha_sana[nodos_sanados] = 0
            self.racha_L[nodos_sanados] = 0
            self.racha_R[nodos_sanados] = 0

        if self.tick % 10 == 0:
            self._compensar_deriva_global(x)

        vecinos_aislados = self.adj_matrix @ self.aislados.astype(np.int32)
        calma_contam = (C_t == 0) & (vecinos_aislados >= self.umbral_vecinos) & (~self.aislados)

        estados = np.zeros(self.N, dtype=np.int8)
        estados[calma_contam] = 1
        estados[self.aislados] = 2
        estados[self.bloqueo_permanente] = 3

        self.tick += 1
        return {"fase": "VIGILANCIA", "codigos": C_t, "estados": estados}
