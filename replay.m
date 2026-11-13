% Regenerate Table 6's 'wj' column in MATLAB or GNU Octave.
% MATLAB's rng('default') is the Mersenne Twister seeded with 5489; Octave loads the same state
% from mt19937_seed5489_state.txt.
if exist('OCTAVE_VERSION', 'builtin')
  rand('state', load('mt19937_seed5489_state.txt'));
else
  rng('default');
end
x = rand(3139, 1);              % draws 0-3128 were consumed before wj
wj = -1 + 2 * x(3130:3139);     % same as rands(1, 10)'
pub = [-0.9964 0.4235 0.7355 -0.7634 -0.9220 0.1964 0.2086 0.03286 -0.9850 0.3779]';
ok = 0;
for i = 1:10
  if str2double(sprintf('%.4g', wj(i))) == pub(i), ok = ok + 1; end
end
fprintf('%d of 10 wj values reproduced in MATLAB/Octave.\n', ok);
