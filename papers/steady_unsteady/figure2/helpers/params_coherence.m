function S = params_coherence(C)
% S2. Raw GSR coherence between each parcel and all other parcels.
S.gsr_values=1;
S.gsr_names={'GSR'};
S.models={'Raw'};
S.conditions={'Rest','Steady','Unsteady'};
S.sessions={'ses-1','ses-2','ses-3'};
S.signal_field='roisignals_GSR';
S.window_samples=116;             % 232 s; four windows cover all 290 samples.
S.overlap_samples=58;
S.window=hamming(S.window_samples);
S.nfft=C.psd.nfft;
S.fs=C.data.FS;
S.starts=1:S.window_samples-S.overlap_samples:C.data.nTR-S.window_samples+1;
S.window_enbw_hz=S.fs*sum(S.window.^2)/sum(S.window)^2;
f=(0:S.nfft/2)'*S.fs/S.nfft;
S.frequency_index=find(f>=C.psd.freq_range(1)&f<=C.psd.freq_range(2));
S.frequency_index(end)=[];
S.freq=f(S.frequency_index);
[~,i083]=min(abs(S.freq-1/12)); [~,i125]=min(abs(S.freq-1/8));
S.band_index={find(S.freq>=C.ple.low_range(1)&S.freq<=C.ple.low_range(2)), ...
    i083-1:i083+1,i125-1:i125+1,find(S.freq>=C.ple.high_range(1)&S.freq<=C.ple.high_range(2))};
S.band_names={'0.01-0.04 Hz','0.083 Hz','0.125 Hz','0.0625-0.25 Hz'};
S.band_keys={'intrinsic','0p083Hz','0p125Hz','broad'};
S.n_perm=C.stats.n_perm;
S.seed=1;
end
