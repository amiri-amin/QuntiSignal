import torch.nn as nn
import torch.nn.functional as F
import torch
from librosa.filters import mel as librosa_mel_fn
import numpy as np

class Audio2Mel(nn.Module):
    def __init__(
        self,
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        sampling_rate=22050,
        n_mel_channels=80,
        mel_fmin=0.0,
        mel_fmax=None,
        device='cuda'
    ):
        super().__init__()
        ##############################################
        # FFT Parameters                              #
        ##############################################
        window = torch.hann_window(win_length, device=device).float()
        mel_basis = librosa_mel_fn(
            sr=sampling_rate, 
            n_fft=n_fft, 
            n_mels=n_mel_channels, 
            fmin=mel_fmin, 
            fmax=mel_fmax
        )
        mel_basis = torch.from_numpy(mel_basis).to(device).float()
        self.register_buffer("mel_basis", mel_basis)
        self.register_buffer("window", window)
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.sampling_rate = sampling_rate
        self.n_mel_channels = n_mel_channels

    def hilbert_transform(self, audio):
        # Compute the Hilbert transform using the analytic signal
        # Perform FFT to obtain the frequency domain representation
        audio_fft = torch.fft.fft(audio, n=self.n_fft)
        
        # Create a frequency mask to zero out the negative frequencies
        h = torch.zeros(audio_fft.shape, device=audio.device, dtype=torch.complex64)
        h[0] = 1  # DC component
        h[1:(self.n_fft // 2)] = 2  # Positive frequencies
        h[(self.n_fft // 2):] = 0  # Negative frequencies
        
        # Apply the mask to the FFT result
        analytic_signal = torch.fft.ifft(audio_fft * h)
        return analytic_signal

    def forward(self, audioin):
        p = (self.n_fft - self.hop_length) // 2
        audio = F.pad(audioin, (p, p), "reflect").squeeze(1)
        
        # Apply the Hilbert transform to the audio
        analytic_signal = self.hilbert_transform(audio)
        
        # Obtain the envelope from the Hilbert transform
        envelope = torch.abs(analytic_signal)
        
        fft = torch.stft(
            audio,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=False,
            return_complex=True  # Ensure the output is a complex tensor
        )
        mel_output = torch.matmul(self.mel_basis, torch.abs(fft).pow(2))
        log_mel_spec = torch.log10(torch.clamp(mel_output, min=1e-5))
        
        # Optionally, return both the log Mel spectrogram and the envelope
        return log_mel_spec, envelope
  