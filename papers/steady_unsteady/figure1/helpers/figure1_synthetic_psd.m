function [spectra,fits] = figure1_synthetic_psd(options)
% Figure 1B illustration only. These are synthetic signals, not empirical PSDs.
arguments
    options.Plot (1,1) logical = true
    options.DrawFile (1,1) string = ""
    options.Seed (1,1) double {mustBeInteger,mustBeNonnegative} = 120926
    options.NewDraws (1,1) logical = false
end
paper = fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(paper);
setup_paths();
P = project_paths('roisignals0322_PSC');
period = [12 8];
n = 1024; tr = 2; runs = 48;
if options.NewDraws
    stream = RandStream('mt19937ar','Seed',options.Seed);
    D.white = randn(stream,runs,n);
    D.phase = rand(stream,runs,2,2).*period;
    D.jitter = (rand(stream,runs,2,270)-.5).*(.9*period);
else
    % Reuse the original PCG64 draws so that changing languages does not
    % change the realization. No BOLD signals or spectra are stored.
    file = options.DrawFile;
    if file=="", file=fullfile(paper,'figure1','inputs','figure1_draws.mat'); end
    D = load(file);
end
f = min(0:n-1,n:-1:1)/(n*tr);
color = max(f,.006).^(-.7);
color(1) = 0;
background = fft(D.white,[],2).*color;
rest = real(ifft(background,[],2));
scale = .33/std(rest(:),1);
signals = zeros(runs,n,3);
signals(:,:,1) = rest*scale;
suppression = [.42 .55];
for k = 1:2
    attenuation = sqrt(1-suppression(k)./(1+(f/.032).^6));
    task = real(ifft(background.*attenuation,[],2))*scale;
    for i = 1:runs
        task(i,:) = task(i,:) + response(D,i,k,period,n,tr);
    end
    signals(:,:,k+1) = task;
end

% Periodic Hann windows, 50% overlap and within-window mean removal.
width = 384; nfft = 1536;
window = .5-.5*cos(2*pi*(0:width-1)/width);
starts = 1:width/2:n-width+1;
density = zeros(nfft/2+1,3);
for start = starts
    block = signals(:,start:start+width-1,:);
    y = fft((block-mean(block,2)).*window,nfft,2);
    density = density + squeeze(mean(abs(y(:,1:nfft/2+1,:)).^2,1));
end
density = density * tr/(numel(starts)*sum(window.^2));
density(2:end-1,:) = 2*density(2:end-1,:);
grid = (0:nfft/2)'/(tr*nfft);
hz = unique([.01;grid(grid>=.01 & grid<.25)]);
power = interp1(grid,density,hz);
keep = all(abs(hz-1./period)>.008,2);
% Fit in linear PSD units. The logarithm only parameterizes the frequency axis.
fref = exp(mean(log(hz(keep))));
[fit,amplitude,exponent] = fit_linear_power_law(power,log(hz/fref),keep);
deviation = power(:,2)-fit(:,2);
labels = ["Rest";"Steady";"Unsteady"];
spectra = array2table([hz power fit(:,2) deviation],'VariableNames', ...
    {'frequency_hz','rest_psd','steady_psd','unsteady_psd','steady_fit_psd','steady_linear_deviation'});
fits = table(labels,repmat(fref,3,1),amplitude(:),exponent(:),'VariableNames', ...
    {'condition','reference_hz','amplitude','exponent'});
out = fullfile(P.results.figure_data,'Figure1','Main');
if ~isfolder(out), mkdir(out); end
writetable(spectra,fullfile(out,'synthetic_spectra.tsv'),'FileType','text','Delimiter','\t');
writetable(fits,fullfile(out,'synthetic_background_fits.tsv'),'FileType','text','Delimiter','\t');
if options.Plot
    draw(hz,power,fit,deviation,labels,fullfile(P.results.panels,'Figure1','Main'));
end
end

function y = response(D,i,k,period,n,tr)
dt = .25; pad = 40;
events = zeros(1,(n*tr+2*pad)/dt);
amp = [.65 .95];
for j = 1:2
    t = period(j):period(j):(numel(events)-1)*dt-2*period(j);
    t = t+D.phase(i,j,k);
    if k==2, t = t+reshape(D.jitter(i,j,1:numel(t)),1,[]); end
    idx = round(t/dt)+1+(0:1/dt-1)';
    events = events + accumarray(idx(:),amp(j),[numel(events),1])';
end
t = 0:dt:36-dt;
h = exp(-t).*(t.^5/factorial(5)-t.^15/(6*factorial(15)));
y = conv(events,h/sum(h));
y = y(1+pad/dt+(0:n-1)*tr/dt);
end

function draw(hz,power,fit,deviation,labels,out)
if ~isfolder(out), mkdir(out); end
names = ["B_synthetic_PSD","B_fitted_background","B_steady_deviation"];
units = ["PSD (synthetic units^2/Hz)","Fitted PSD (synthetic units^2/Hz)","Steady PSD deviation (synthetic units^2/Hz)"];
colors = [102 118 129;36 90 217;221 75 54]/255;
for k = 1:3
    fig = figure('Visible','off','Color','w','Position',[100 100 480 300]);
    clean = onCleanup(@() close(fig));
    ax = axes(fig); hold(ax,'on'); ax.XScale='log';
    if k<3
        ax.YScale='log'; ax.ColorOrder=colors;
        series=power;
        if k==2, series=fit; end
        plot(ax,hz,series,'LineWidth',1.4);
        if k==1
            plot(ax,hz,fit(:,2),'--','Color',colors(2,:));
            legend(ax,[labels;"Steady background"],'Box','off','FontSize',8,'Location','southwest');
        else
            legend(ax,labels,'Box','off','FontSize',8,'Location','southwest');
        end
    else
        plot(ax,hz,deviation,'Color',colors(2,:),'LineWidth',1.4);
        yline(ax,0,':');
    end
    xline(ax,[1/12 1/8],':','HandleVisibility','off');
    set(ax,'XLim',[.01 .25],'XTick',[.01 .02 .04 1/12 1/8 .25], ...
        'XTickLabel',{'0.01','0.02','0.04','0.083','0.125','0.25'},'XMinorTick','off');
    xlabel(ax,'Frequency (Hz)'); ylabel(ax,units(k));
    exportgraphics(ax,fullfile(out,names(k)+".png"),'Resolution',600);
    clear clean
end
end
