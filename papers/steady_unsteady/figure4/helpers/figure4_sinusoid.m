function [T,curves] = figure4_sinusoid()
% Power retained after projecting test sinusoids onto each Steady HRF design.
paper=fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(paper);
setup_paths();
[P,C]=figure_setup();
D=build_hrf_comparison_designs(P,C);
time=(0:C.data.nTR-1)'*C.data.TR;
phase=(0:359)*pi/180;
names=["Canonical","Flexible"];
T=table();
curves=table((0:359)','VariableNames',{'Phase_deg'});
for hz=[1/12 1/8]
    y=sin(2*pi*hz*time+phase);
    bins=1+round(hz*C.psd.nfft/C.data.FS)+(-1:1);
    p=periodogram(y,[],C.psd.nfft,C.data.FS);
    for model=1:2
        X=D(1).X{model};
        residual=y-X*(X\y);
        q=periodogram(residual,[],C.psd.nfft,C.data.FS);
        fraction=sum(q(bins,:),1)./sum(p(bins,:),1);
        column=sprintf('UESTC%03d_%s_pct',round(1000*hz),names(model));
        curves.(column)=100*fraction(:);
        T=[T;table(names(model),hz,numel(phase),100*mean(fraction), ...
            'VariableNames',{'HRF','Frequency_Hz','Phases','PercentRetained'})];
    end
end
out=fullfile(P.results.figure_data,'Figure4','Supplement');
if ~isfolder(out), mkdir(out); end
writetable(curves,fullfile(out,'UESTC_sinusoid.csv'));
writetable(T,fullfile(out,'sinusoid_projection.tsv'),'FileType','text','Delimiter','\t');
end

