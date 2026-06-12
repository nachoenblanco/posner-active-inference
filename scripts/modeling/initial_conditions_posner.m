%% A draft primer on modeling our Posner task with Active Inference

% clear all; close all; clc;

rng(1)

%% 1. Set up model structure
% Three time points (T), in which the agent (1) sees the cue (and holds),
% then (2) the target (and chooses right or left), then (3) sees their own
% action

T = 3; 

% Priors about initial states: D and d
% =========================================================================

%--------------------------------------------------------------------------
% Specify prior probabilities about initial states in the generative 
% process (D)
% Note: By default, these will also be the priors for the generative model
%--------------------------------------------------------------------------

% We define two factors: 
% A "world" factor (F1), defining the location of the target ('l', 'r')
% A behaviour factor (F2), defining the FOUR possible states of the trial/hand
% ('wait_cue', 'wait_target', 'choose l', 'choose r')

% Our experiment shuffled target location assuring 50% in each side; thus, we don't estimate any change in d over time. 
D{1} = [.5 .5]'; 

% For F2, the agent always starts waiting for the cue: 
D{2} = [1 0 0 0]';

% State-outcome mappings and beliefs: A and a
% =========================================================================

%--------------------------------------------------------------------------
% Specify the probabilities of outcomes given each state in the generative 
% process (A)
% This includes one matrix per outcome modality
% Note: By default, these will also be the beliefs in the generative model
%--------------------------------------------------------------------------

% We have three modalities of observations: 
% M1 (vision cue) with 3 obs ('none','cue L','cue R')
% M2 (vision target) with 3 obs ('none','target L','target R')
% M3 (hand proprioception) with 3 obs ('waiting', 'choose L (press Z)', 'choose R (press M)')

Ns = [length(D{1}) length(D{2})]; % number of states in each state factor (2 and 4)

% -------------------------------------------------------------------------
% M1: Vision Cue
% -------------------------------------------------------------------------

% Size: 3 (Obs: none, cue L, cue R) x 2 (F1: L, R) x 4 (F2: wait cue, wait target, L, R)
A{1} = zeros(3, 2, 4);
cue_val = 0.8; % Initial cue validity (given a spatial cue is shown)
p_spat = 0.80; % Prob of spatial cue vs no cue (80% from dataset)

% When agent is in state 1 ('wait_cue'), it sees the cue probabilistically
% If F1=1 (Target L), Cue is none (prob 1-p_spat), L (p_spat*cue_val), or R (p_spat*(1-cue_val))

A{1}(:, 1, 1) = [1 - p_spat;        % No cue
                p_spat * cue_val;      % Cue with cue_val prob its valid
                p_spat * (1-cue_val)]; % Cue with 1-cue_val prob its valid

% If F1=2 (Target R), Cue is none (prob 1-p_spat), R (p_spat*cue_val), or L (p_spat*(1-cue_val))

A{1}(:, 2, 1) = [1 - p_spat;        % No cue
                p_spat * (1-cue_val);  % Cue with 1-cue_val prob its valid
                p_spat * cue_val];     % Cue with cue_val prob its valid

% In all other states (F2=2,3,4), the cue disappears (obs = 'none')

for f2 = 2:4
    A{1}(:, 1, f2) = [1; 0; 0];
    A{1}(:, 2, f2) = [1; 0; 0];
end

% -------------------------------------------------------------------------
% M2: Vision Target
% -------------------------------------------------------------------------

% Size: 3 (Obs: none, target L, target R) x 2 (F1: L, R) x 4 (F2: wait cue, wait target, L, R)

A{2} = zeros(3, 2, 4);

% When agent is in state 2 ('wait_target'), it sees the true target perfectly

% If F1=1 (Target L), observes Target L

A{2}(:, 1, 2) = [0; 1; 0];

% If F1=2 (Target R), observes Target R

A{2}(:, 2, 2) = [0; 0; 1];

% In all other states, the target is absent (obs = 'none')

for f2 = [1, 3, 4]
    A{2}(:, 1, f2) = [1; 0; 0];
    A{2}(:, 2, f2) = [1; 0; 0];
end

% -------------------------------------------------------------------------
% M3: Proprioception (Hand)
% -------------------------------------------------------------------------

% Size: 3 (Obs: wait, choose L, choose R) x 2 (F1) x 4 (F2)

A{3} = zeros(3, 2, 4);

% Proprioception depends entirely on F2, regardless of F1 (Target location)

for f1 = 1:2
    A{3}(:, f1, 1) = [1; 0; 0]; % 'wait_cue'    -> obs 'wait'
    A{3}(:, f1, 2) = [1; 0; 0]; % 'wait_target' -> obs 'wait'
    A{3}(:, f1, 3) = [0; 1; 0]; % 'choose L'    -> obs 'choose L'
    A{3}(:, f1, 4) = [0; 0; 1]; % 'choose R'    -> obs 'choose R'
end

% -------------------------------------------------------------------------
% Transition between hidden states B and b, one per factor
% -------------------------------------------------------------------------

% B{1}: Target (World)
% Size: 2 (Future) x 2 (Present) x 1 (Action)
B{1} = zeros(2, 2, 1);
psi = 1.0; % Volatility precision (will be ESTIMATED to model IOR)
% spm_softmax controls how sharp the identity matrix is
B{1}(:, :, 1) = spm_softmax(psi * eye(2));

% B{2}: Phase/Hand (Agent)
% Size: 4 (Future) x 4 (Present) x 3 (Actions: Wait, L, R)
B{2} = zeros(4, 4, 3);

for u = 1:3
    % State 1 (Wait Cue): any action strictly forces transition to 
    % State 2 (Wait Target). This enforces the trial temporal structure.
    B{2}(2, 1, u) = 1;
    
    % States 3 and 4 (Already chose L or R): absorbing states.
    B{2}(3, 3, u) = 1;
    B{2}(4, 4, u) = 1;
end

% State 2 (Wait Target): Here manual actions determine the future state
B{2}(2, 2, 1) = 1; % Action 1 (Wait) -> Stays in Wait Target
B{2}(3, 2, 2) = 1; % Action 2 (Press L) -> Transitions to Choose L
B{2}(4, 2, 3) = 1; % Action 3 (Press R) -> Transitions to Choose R

% -------------------------------------------------------------------------
% Prior preferences over outcomes C, one matrix per modality
% -------------------------------------------------------------------------
% Size: Observations x Time (T)

% For parameter estimation using empirical clamped actions, we can leave 
% preferences flat (zeros), as the empirical actions will guide the inversion.
% T = 3 (Cue phase, Target phase, Response phase)

C{1} = zeros(3, 3); % M1: Vision Cue
C{2} = zeros(3, 3); % M2: Vision Target
C{3} = zeros(3, 3); % M3: Proprioception (Hand)

% -------------------------------------------------------------------------
% Allowed Policies (V)
% -------------------------------------------------------------------------
% Size: (T-1) x Num_Policies x Num_Factors
% We explicitly define the 2 only valid temporal sequences of actions so 
% SPM doesn't waste time evaluating impossible actions (like pressing L at t=1, 
% which we are not interested in modeling).

% Number of valid policies = 2 (Policy 1: Press L, Policy 2: Press R)
V = zeros(2, 2, 2); % 2 transitions (t1->t2, t2->t3) x 2 policies x 2 factors

% Factor 1 is uncontrollable (Action is always 1)
V(:, :, 1) = 1;

% Factor 2 (Hand):
% Policy 1 (Press L): Wait at t=1, Press L (Action 2) at t=2
V(1, 1, 2) = 1; 
V(2, 1, 2) = 2; 

% Policy 2 (Press R): Wait at t=1, Press R (Action 3) at t=2
V(1, 2, 2) = 1; 
V(2, 2, 2) = 3;

% =========================================================================
% 2. Define MDP Structure
% =========================================================================
% We package all the matrices into the main MDP structure that will be 
% passed to the parameter estimation script.

MDP.T = 3;                      % Number of time steps per trial
MDP.V = V;                      % Allowed policies
MDP.A = A;                      % Likelihood (Observation model)
MDP.B = B;                      % Transitions
MDP.C = C;                      % Preferences
MDP.D = D;                      % Priors over hidden states

% Base parameters (these serve as the starting point; during estimation,
% Newton-Gauss will overwrite the ones we tell it to fit).
MDP.alpha = 4;                  % Action precision (will estimate to absorb errors)
MDP.beta  = 1;                  % Expected precision
MDP.tau   = 12;                 % Time constant (will estimate for RTs)
MDP.cue_val = cue_val;          % Cue validity belief (will estimate)
MDP.psi   = psi;                % IOR decay / Volatility (will estimate)

% =========================================================================
% 3. Save Base Structure
% =========================================================================
% Save the MDP structure to a .mat file so it can be modularly loaded by 
% the parameter estimation scripts without having to re-run this entire script.
save('/Users/nacho/Library/CloudStorage/OneDrive-UniversidadPontificiaComillas/Lab/00.Modelado/00.posner/00.data/02.initial_conditions_structures/posner_mdp_base.mat', 'MDP');
