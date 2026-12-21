function power = scan_psd(x,fs,nfft,method,window,confounds)
% Columns are parcels. Use the original sample grid in all three analyses.
switch string(method)
    case "periodogram"
        power=periodogram(x,[],nfft,fs);
    case "Welch"
        power=pwelch(x,hamming(window),window/2,nfft,fs);
    case "Spike"
        % One indicator per flagged volume is equivalent to fitting the trend
        % on retained observations and assigning zero residuals to outliers.
        flag=confounds.framewise_displacement>.5 | confounds.std_dvars>1.5;
        n=size(x,1);
        X=[ones(n,1) linspace(-1,1,n)'];
        y=x-X*(X(~flag,:)\x(~flag,:));
        y(flag,:)=0;
        power=periodogram(y,[],nfft,fs)*n/nnz(~flag);
end
end
