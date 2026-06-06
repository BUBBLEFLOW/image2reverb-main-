import numpy
import torch
import librosa


class STFT(torch.nn.Module):
    """
    Gencho-style complex RIR spectrogram representation.

    The old pipeline estimated only log-magnitude spectra and reconstructed
    RIRs with random phase.  Here we keep phase by generating a two-channel
    power-compressed complex STFT: channel 0 is real, channel 1 is imaginary.
    """

    def __init__(
        self,
        n_fft=1024,
        hop_length=256,
        power=0.3,
        beta=2.0,
        mu=255.0,
        inverse_peak=None,
        peak_normalize=False,
    ):
        super().__init__()
        self._eps = 1e-8
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.power = power
        self.beta = beta
        self.mu = mu
        self.inverse_peak = inverse_peak
        self.peak_normalize = peak_normalize

    def _normalize_audio(self, audio):
        audio = numpy.asarray(audio, dtype=numpy.float32)
        if audio.ndim > 1:
            audio = numpy.mean(audio, axis=-1)
        peak = numpy.max(numpy.abs(audio))
        if peak < self._eps:
            return audio
        return audio / peak

    def _mu_law_encode(self, audio):
        audio = numpy.clip(audio, -1.0, 1.0)
        return numpy.sign(audio) * numpy.log1p(self.mu * numpy.abs(audio)) / numpy.log1p(self.mu)

    def _mu_law_decode(self, audio):
        audio = numpy.clip(audio, -1.0, 1.0)
        return numpy.sign(audio) * (numpy.expm1(numpy.abs(audio) * numpy.log1p(self.mu)) / self.mu)

    def _compress_complex(self, coeffs):
        magnitude = numpy.abs(coeffs)
        phase = numpy.exp(1j * numpy.angle(coeffs))
        compressed = self.beta * ((magnitude + self._eps) ** self.power) * phase
        return numpy.stack((compressed.real, compressed.imag), axis=0)

    def _decompress_complex(self, spec):
        compressed = (spec[0] + (1j * spec[1])) / self.beta
        magnitude = numpy.maximum(numpy.abs(compressed), self._eps) ** (1.0 / self.power)
        phase = numpy.exp(1j * numpy.angle(compressed))
        return magnitude * phase

    def transform(self, audio):
        audio = numpy.asarray(audio, dtype=numpy.float32)
        if audio.ndim > 1:
            audio = numpy.mean(audio, axis=-1)
        if self.peak_normalize:
            audio = self._normalize_audio(audio)
        audio = self._mu_law_encode(audio)
        coeffs = librosa.stft(audio, n_fft=self.n_fft, hop_length=self.hop_length)[:-1, :]
        return torch.from_numpy(self._compress_complex(coeffs).astype(numpy.float32))

    def inverse(self, spec):
        s = spec.cpu().detach().numpy()
        legacy_magnitude = s.ndim == 2 or (s.ndim == 3 and s.shape[0] == 1)
        if legacy_magnitude:
            s = s.squeeze()
            s = numpy.exp((((s + 1) * 0.5) * 19.5) - 17.5) - self._eps
            rp = numpy.random.uniform(-numpy.pi, numpy.pi, s.shape)
            coeffs = s * (numpy.cos(rp) + (1.j * numpy.sin(rp)))
        else:
            coeffs = self._decompress_complex(s)

        coeffs = numpy.pad(coeffs, ((0, 1), (0, 0)), mode="constant")
        y = librosa.istft(coeffs, hop_length=self.hop_length)
        if not legacy_magnitude:
            y = self._mu_law_decode(y)
        if self.inverse_peak is None:
            return y
        peak = numpy.max(numpy.abs(y))
        return (self.inverse_peak * y) / peak if peak > self._eps else y

    def magnitude(self, spec, decompress=True):
        s = spec.detach().float()
        if s.dim() >= 3 and s.shape[-3] == 2:
            real = s.select(-3, 0)
            imag = s.select(-3, 1)
            if decompress:
                real = real / self.beta
                imag = imag / self.beta
            mag = torch.sqrt(real.square() + imag.square() + self._eps)
            if decompress:
                mag = torch.clamp(mag, min=self._eps).pow(1.0 / self.power)
            return mag.unsqueeze(-3)
        return s.abs() if s.dim() >= 3 else s.abs().unsqueeze(0)
