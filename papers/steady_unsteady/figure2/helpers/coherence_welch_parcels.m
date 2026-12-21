function roi = coherence_welch_parcels(signal, S)
% signal: samples x parcels. roi: frequency x parcel, excluding self-pairs.
Y = double(signal);
Y = Y-mean(Y,1);
nROI = size(Y,2);
F = zeros(numel(S.freq),nROI,numel(S.starts));
for w = 1:numel(S.starts)
    rows = S.starts(w)+(0:S.window_samples-1);
    X = fft(Y(rows,:).*S.window,S.nfft,1);
    F(:,:,w) = X(S.frequency_index,:);
end

roi = zeros(numel(S.freq),nROI);
for k = 1:numel(S.freq)
    X = reshape(F(k,:,:),nROI,[]);
    X = X./sqrt(sum(abs(X).^2,2));
    % Pair coherence is abs(X*X').^2. Sum each row without storing every edge.
    total = sum(real((X*(X'*X)).*conj(X)),2);
    self = sum(abs(X).^2,2).^2;
    roi(k,:) = (total-self)'/(nROI-1);
end
end
