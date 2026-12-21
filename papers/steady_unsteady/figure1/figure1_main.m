function [spectra,fits] = figure1_main(varargin)
% Figure 1B. The remaining panels are schematic artwork.
addpath(fileparts(fileparts(mfilename('fullpath'))));
setup_paths();
[spectra,fits] = figure1_synthetic_psd(varargin{:});
end
