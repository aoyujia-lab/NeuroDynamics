function S = figure6_supplement(options)
% Run or load the Figure 6 simulation and render Supplementary Figure 19.
arguments
    options.Recalculate (1,1) logical = false
    options.SimulationFile (1,1) string = ""
    options.Plot (1,1) logical = true
end
S = figure6_main(Recalculate=options.Recalculate,SimulationFile=options.SimulationFile, ...
    Plot=options.Plot,Section="supplement");
end
