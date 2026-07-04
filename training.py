# QuntiSignal
# Copyright (c) 2024 Amin Amiri
# Licensed under the MIT License. See LICENSE and NOTICE in the project root.

import torch
import torch.optim as optim
import customAudioDataset as data
import os
import torch.backends.cudnn as cudnn

from model import EncodecModel 
from msstftd import MultiScaleSTFTDiscriminator
from audio_to_mel import Audio2Mel

# Define constants
EPSILON = 1e-8  
BATCH_SIZE = 2  
TENSOR_CUT = 50000  
MAX_EPOCH = 10000  
SAVE_FOLDER = 'saves/new7/'  
SAVE_LOCATION = f'{SAVE_FOLDER}batch{BATCH_SIZE}_cut{TENSOR_CUT}_'  

if not os.path.exists(SAVE_FOLDER):
    os.makedirs(SAVE_FOLDER)

def total_loss(fmap_real, logits_fake, fmap_fake, wav1, wav2, sample_rate=24000):
    relu = torch.nn.ReLU()
    l1Loss = torch.nn.L1Loss(reduction='mean')
    l2Loss = torch.nn.MSELoss(reduction='mean')
    loss = torch.tensor([0.0], device='cuda', requires_grad=True)
    factor = 100 / (len(fmap_real) * len(fmap_real[0]))

    for tt1 in range(len(fmap_real)):
        loss = loss + (torch.mean(relu(1 - logits_fake[tt1])) / len(logits_fake))
        for tt2 in range(len(fmap_real[tt1])):
            loss = loss + (l1Loss(fmap_real[tt1][tt2].detach(), fmap_fake[tt1][tt2]) * factor)
    loss = loss * (2/3)

    # Ensure the sizes of wav1 and wav2 match for loss calculation
    min_length = min(wav1.shape[-1], wav2.shape[-1])
    wav1, wav2 = wav1[..., :min_length], wav2[..., :min_length]

    for i in range(5, 11):
        fft = Audio2Mel(win_length=2 ** i, hop_length=2 ** i // 4, n_mel_channels=64, sampling_rate=sample_rate)

        # Apply the FFT to wav1 and wav2
        fft_wav1 = fft(wav1)
        fft_wav2 = fft(wav2)

        # Check if the output is a tuple, and extract the desired component
        if isinstance(fft_wav1, tuple):
            fft_wav1 = fft_wav1[0]  # Assuming you want the magnitude spectrogram
        if isinstance(fft_wav2, tuple):
            fft_wav2 = fft_wav2[0]  # Assuming you want the magnitude spectrogram

        # Compute L1 and L2 losses
        loss = loss + l1Loss(fft_wav1, fft_wav2) + l2Loss(fft_wav1, fft_wav2)

    loss = (loss / 6) + l1Loss(wav1, wav2)
    return loss


def disc_loss(logits_real, logits_fake):
    cx = torch.nn.ReLU()  
    lossd = torch.tensor([0.0], device='cuda', requires_grad=True)  
    for tt1 in range(len(logits_real)):
        lossd = lossd + torch.mean(cx(1 - logits_real[tt1])) + torch.mean(cx(1 + logits_fake[tt1]))  
    lossd = lossd / len(logits_real)  
    return lossd

def pad_sequence(batch):
    batch = [item.permute(1, 0) for item in batch]  
    batch = torch.nn.utils.rnn.pad_sequence(batch, batch_first=True, padding_value=0.)  
    batch = batch.permute(0, 2, 1)  
    return batch

def collate_fn(batch):
    batch = [item for item in batch if item is not None]  

    if len(batch) == 0:
        return None  

    tensors = []

    for waveform, _ in batch:
        tensors += [waveform]  

    tensors = pad_sequence(tensors)  
    return tensors  

def training(max_epoch=5, log_interval=20, fixed_length=0, tensor_cut=100000, batch_size=8):
    csv_path = '../datasets/e-gmd-v1.0.0/fileTRAIN.csv'  
    data_path = '../datasets/e-gmd-v1.0.0'  

    if fixed_length > 0:
        trainset = data.CustomAudioDataset(csv_path, data_path, tensor_cut=tensor_cut, fixed_length=fixed_length)
    else:
        trainset = data.CustomAudioDataset(csv_path, data_path, tensor_cut=tensor_cut)

    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)

    cudnn.benchmark = True  

    target_bandwidths = [1.5, 3., 6, 12., 24.]  
    sample_rate = 24000  
    channels = 1  

    model = EncodecModel._get_model(
        target_bandwidths, sample_rate, channels,
        causal=False, model_norm='time_group_norm', audio_normalize=True,
        segment=1., name='my_encodec_24khz')

    model.train()  
    model.train_quantization = True  
    model.cuda()  

    disc = MultiScaleSTFTDiscriminator(filters=32)  
    disc.train()  
    disc.cuda()  

    lr = 0.01  
    optimizer = optim.AdamW([{'params': model.parameters(), 'lr': lr}], betas=(0.8, 0.99))
    optimizer_disc = optim.AdamW([{'params': disc.parameters(), 'lr': lr}], betas=(0.8, 0.99))

    def train(epoch):
        last_loss = 0  
        train_d = False  
        print(f'----------------------------------------  <<QuantiSignal>> Epoch: {epoch} ----------------------------------------')
      
        for batch_idx, input_wav in enumerate(trainloader):
            if input_wav is None:
                continue  
          
            train_d = not train_d  
            input_wav = input_wav.cuda()  
            optimizer.zero_grad()  
            model.zero_grad()  
            optimizer_disc.zero_grad()  
            disc.zero_grad()  
          
            output, loss_enc, _ = model(input_wav)  

            # Ensure output matches input size
            min_length = min(input_wav.shape[-1], output.shape[-1])
            input_wav, output = input_wav[..., :min_length], output[..., :min_length]

            logits_real, fmap_real = disc(input_wav)  

            if train_d:
                logits_fake, _ = disc(output.detach())  
                disc_loss_value = disc_loss(logits_real, logits_fake)  
                if disc_loss_value > last_loss / 2:  
                    disc_loss_value.backward()  
                    optimizer_disc.step()  
                last_loss = 0
          
            logits_fake, fmap_fake = disc(output)  
            gen_loss = total_loss(fmap_real, logits_fake, fmap_fake, input_wav, output)  
            last_loss += gen_loss.item()  
            loss_enc.backward(retain_graph=True)  
            gen_loss.backward()  
            optimizer.step()  

            if batch_idx % log_interval == 0:
                print("Print GPU memory info, idle and total memory: ",torch.cuda.mem_get_info())  
                print(f"Train Epoch: {epoch} [{batch_idx * len(input_wav)}/{len(trainloader.dataset)} "
                      f"({100. * batch_idx / len(trainloader):.0f}%)]\t"
                      f"Generator Loss: {gen_loss.item():.6f}\t"
                      f"Discriminator Loss: {disc_loss_value.item():.6f}\t"
                      f"Encoder Loss: {loss_enc.item():.6f}")

    def adjust_learning_rate(optimizer, epoch):
        if epoch % 80 == 0:  
            for param_group in optimizer.param_groups:
                param_group['lr'] = param_group['lr'] * 0.1

    for epoch in range(1, max_epoch):
        train(epoch)  
        torch.save(model.state_dict(), f'{SAVE_LOCATION}epoch{epoch}.pth')  
        torch.save(disc.state_dict(), f'{SAVE_LOCATION}epoch{epoch}_disc.pth')  

        adjust_learning_rate(optimizer, epoch)  
        adjust_learning_rate(optimizer_disc, epoch)  

training(max_epoch=MAX_EPOCH, log_interval=100, fixed_length=0, batch_size=BATCH_SIZE, tensor_cut=TENSOR_CUT)
