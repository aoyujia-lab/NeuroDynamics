function [pulses, drive, onsets] = figure7_seed_protocols(C, F, D)
% Generate both stimulus streams for Rest, Steady and Unsteady.

nFull = floor((C.jr.teq + C.jr.tmax) / C.jr.dt);
onsets = D.onsets;

%% Neural-resolution pulses and TR-averaged stimulus regressors
start = round((C.jr.teq + F.balloon_trim_sec) / C.jr.dt) + 1;
ds = round(C.data.TR / C.jr.dt);
for condition = 1:3
    pulse = zeros(nFull, 2, 'uint8');
    for stream = 1:2
        for onset = onsets{condition}{stream}
            first = start + round(onset / C.jr.dt);
            last = min(nFull, first + round(D.width(condition) / C.jr.dt) - 1);
            pulse(first:last, stream) = 1;
        end
    end
    pulses{condition} = pulse;
    kept = pulse(start:end, :);
    nTR = floor(size(kept, 1) / ds);
    averaged = squeeze(mean(reshape(double(kept(1:nTR * ds, :)), ds, nTR, 2), 1));
    drive{condition} = averaged(F.drop_TR + 1:end, :);
end
end
