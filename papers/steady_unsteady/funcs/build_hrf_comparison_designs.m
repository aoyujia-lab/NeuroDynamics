function D = build_hrf_comparison_designs(P,C)
% Original onset-only GLM versus the nested SPM informed HRF basis.
dt = 1/C.glm.highResFactor;
t = 0:dt:C.glm.totalDuration;
bf.dt = dt; bf.T = 1;
bf.name = 'hrf (with time and dispersion derivatives)';
bf = spm_get_bf(bf);
basis = bf.bf;
h = spm_hrf(dt);
basis(:,1) = h(:)/max(h);
path = P.data.events;
events = readmatrix(path);
elapsed = (events(:,1)-events(1,1))/1000;
names = {'Steady','Unsteady'};
width = C.glm.pulseWidth;
for k = 1:numel(names)
    if k == 1
        left = 0:12:C.glm.totalDuration;
        right = 2:8:C.glm.totalDuration;
    else
        left = round(elapsed(events(:,2)==6),1);
        right = round(elapsed(events(:,2)==9),1);
    end
    L = event_basis(left,t,width,basis,C);
    R = event_basis(right,t,width,basis,C);
    D(k).name = names{k};
    D(k).left_onsets = left;
    D(k).right_onsets = right;
    D(k).pulse_width = width;
    D(k).X = {[L(:,1) R(:,1) ones(C.data.nTR,1)], ...
        [L R ones(C.data.nTR,1)]};
    if C.psd.linear_detrend
        time = linspace(-1,1,C.data.nTR)';
        D(k).X = cellfun(@(X)[X time],D(k).X,'UniformOutput',false);
    end
    D(k).basis = basis;
    D(k).basis_time = (0:size(basis,1)-1)'*dt;
end
end

function X = event_basis(onsets,t,width,basis,C)
pulse = zeros(size(t));
for onset = onsets(:)'
    pulse(t>=onset & t<onset+width) = 1;
end
step = round(C.data.TR/(t(2)-t(1)));
n = round(C.glm.totalDuration/C.data.TR);
for ib = 1:3
    y = conv(pulse(:),basis(:,ib));
    y = y(1:numel(t)); y = y(1:step:end);
    X(:,ib) = y(C.glm.dropTR+1:n);
end
end
