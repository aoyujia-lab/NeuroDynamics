function [bold, info] = figure7_network_bold(C, F, W, pulses, input_mask, amplitude, seed, max_seconds)
% Integrate the Jansen-Rit and Balloon equations and keep TR-sampled BOLD.
% W(i,j) denotes j to i. Reuse the seed to match neural noise across configurations.

%% Initialization
dt = C.jr.dt;
n = size(W, 1);
nFull = floor((C.jr.teq+C.jr.tmax)/dt);
nBurn = round(C.jr.teq/dt);
nTrim = round(F.balloon_trim_sec/dt);
ds = round(C.data.TR/dt);
sample_times = nBurn+nTrim+1:ds:nFull;
bold = zeros(numel(sample_times), n);
sample = 0;
x0 = .131*ones(n, 1);
x1 = .171*ones(n, 1);
x2 = .343*ones(n, 1);
x3 = .21*ones(n, 1);
v0 = 3.07*ones(n, 1);
v1 = 2.96*ones(n, 1);
v2 = 25.36*ones(n, 1);
v3 = 2.42*ones(n, 1);
s = .1*ones(n, 1);
flow = ones(n, 1);
volume = ones(n, 1);
q = ones(n, 1);
A = C.jr.A;
B = C.jr.B;
a = C.jr.a_vel;
b = C.jr.b_vel;
ad = C.jr.ad_vel;
cc = C.jr.C;
C1 = cc*C.jr.C1;
C2 = cc*C.jr.C2;
C3 = cc*C.jr.C3;
C4 = cc*C.jr.C4;
H = F.balloon;
k1 = 4.3*H.nu*H.E0*H.TE;
k2 = H.epsilon*H.r0*H.E0*H.TE;
k3 = 1-H.epsilon;
stream = RandStream('mt19937ar', 'Seed', seed);
timer = tic;
info.complete = false;
info.valid = true;
%% Euler integration
for step = 1:nFull
    z = C.jr.G*(W*x3);
    firing = 2*C.jr.e0./(1+exp(C.jr.r0*(C.jr.v0-(C2*x1-C4*x2+cc*C.jr.alpha*z))));
    % Integrate the Balloon model after neural burn-in and retain BOLD after settling.
    if step>nBurn
        if step >= sample_times(1) && mod(step-sample_times(1), ds) == 0
            sample = sample+1;
            bold(sample, :) = H.V0*(k1*(1-q)+k2*(1-q./volume)+k3*(1-volume))';
        end
        if step<nFull
            dsig = firing-s/H.taus-(flow-1)/H.tauf;
            dv = (flow-volume.^(1/H.alpha))/H.tauo;
            dq = (flow.*(1-(1-H.E0).^(1./flow))/H.E0-q.*volume.^(1/H.alpha-1))/H.tauo;
            flow = flow+dt*s;
            s = s+dt*dsig;
            volume = volume+dt*dv;
            q = q+dt*dq;
        end
    end
    % Both external input and noise contribute to excitatory drive.
    if step<nFull
        noise = C.jr.sigma*randn(stream, 1, n)';
        u = amplitude*(input_mask*double(pulses(step, :))');
        exc = 2*C.jr.e0./(1+exp(C.jr.r1*(C.jr.v0-(C1*x0-cc*C.jr.beta*x2))));
        inh = 2*C.jr.e0./(1+exp(C.jr.r2*(C.jr.v0-C3*x0)));
        dv0 = A*a*firing-2*a*v0-a^2*x0;
        dv1 = A*a*(C.jr.p+noise+u+exc)-2*a*v1-a^2*x1;
        dv2 = B*b*inh-2*b*v2-b^2*x2;
        dv3 = A*ad*firing-2*ad*v3-ad^2*x3;
        x0 = x0+dt*v0;
        x1 = x1+dt*v1;
        x2 = x2+dt*v2;
        x3 = x3+dt*v3;
        v0 = v0+dt*dv0;
        v1 = v1+dt*dv1;
        v2 = v2+dt*dv2;
        v3 = v3+dt*dv3;
    end
    % Flag numerical divergence and check the time limit for smoke runs.
    if mod(step, 2000) == 0
        if ~all(isfinite([x0;x1;x2;x3;flow;volume;q])) || ~isreal(q)
            info.valid = false;
            break
        end
        if toc(timer)>max_seconds
            break;
        end
    end
end
%% Output
info.complete = step == nFull;
info.seconds = toc(timer);
info.steps = step;
if info.complete && info.valid
    bold = bold(F.drop_TR+1:end, :);
else
    bold = [];
end
end
