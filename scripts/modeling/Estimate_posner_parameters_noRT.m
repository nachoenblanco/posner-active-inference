 function [Ep, Cp, F] = Estimate_posner_parameters(DCM)
% Estimate_posner_parameters
% Inverts the Posner POMDP using SPM's Newton-Gauss optimization.
%
% INPUT:
% DCM.MDP : Array of MDP structures (one per trial) for a single subject
%
% OUTPUT:
% Ep : Estimated parameters (posterior expectations)
% Cp : Posterior covariance
% F  : Free Energy (model evidence)

    % 1. Prior expectations (pE) and prior covariances (pC)
    % ---------------------------------------------------------------------
    pE.psi   = log(1.0);       % IOR decay / Volatility (positive)
    pE.zeta  = spm_logit(0.8); % Cue validity belief (bounded 0 to 1)
    pE.beta  = log(1.0);       % EFE precision (positive)
    pE.alpha = log(16.0);      % Action precision (positive)
    
    pC.psi   = 1/2; 
    pC.zeta  = 1/2;
    pC.beta  = 1/2; 
    pC.alpha = 1/2;
    
    % 2. Specify model for spm_nlsi_Newton
    % ---------------------------------------------------------------------
    M.L     = @posner_likelihood; 
    M.pE    = pE;
    M.pC    = pC;
    M.hE    = 0;
    M.hC    = 0;
    
    % Pack DCM into U
    U = DCM;
    Y = []; 
    
    % 3. Invert the model
    % ---------------------------------------------------------------------
    % Depending on the SPM version, spm_nlsi_Newton may return 3 or 4 arguments.
    try
        [Ep, Cp, Eh, F] = spm_nlsi_Newton(M, U, Y);
    catch
        [Ep, Cp, F] = spm_nlsi_Newton(M, U, Y);
    end
    
    % 4. Transform parameters back
    % ---------------------------------------------------------------------
    Ep.psi   = exp(Ep.psi);
    Ep.zeta  = 1 / (1 + exp(-Ep.zeta)); % spm_invlogit
    Ep.beta  = exp(Ep.beta);
    Ep.alpha = exp(Ep.alpha);
end

function L = posner_likelihood(P, M, U, Y)
% Calculates the log-likelihood of the subject's actions given the parameters P

    DCM = U;
    MDP = DCM.MDP;
    
    % Transform parameters
    psi   = exp(P.psi);
    zeta  = 1 / (1 + exp(-P.zeta));
    beta  = exp(P.beta);
    alpha = exp(P.alpha);
    
    p_spat = 0.80; % Base probability of spatial cue vs no cue
    
    L = 0; 
    
    for i = 1:numel(MDP)
        % 1. Re-build A{1} based on zeta (Cue validity)
        % If F1=1 (Target L)
        MDP(i).A{1}(:, 1, 1) = [1 - p_spat; p_spat * zeta; p_spat * (1-zeta)];
        % If F1=2 (Target R)
        MDP(i).A{1}(:, 2, 1) = [1 - p_spat; p_spat * (1-zeta); p_spat * zeta];
        
        % 2. Re-build B{1} based on psi (IOR Volatility)
        MDP(i).B{1}(:, :, 1) = spm_softmax(psi * eye(2));
        
        % 3. Set standard precisions
        MDP(i).beta  = beta;
        MDP(i).alpha = alpha;
        
        % 4. Extract empirical action (Transition t2->t3)
        emp_action = MDP(i).u(2, 2); % 2 (Press L) or 3 (Press R)
        MDP(i).u = []; 
        
        % 5. Solve MDP
        mdp_solved = spm_MDP_VB_X(MDP(i));
        
        % 6. Score empirical action
        % SPM sometimes "prunes" implausible policies (Occam's window, zeta).
        % We must find the index of the empirical action among the SURVIVING policies.
        emp_action_val = emp_action; % This is 2 (L) or 3 (R)
        surviving_policies = squeeze(mdp_solved.V(2, :, 2)); % Actions for Transition 2, Factor 2
        actual_policy_idx = find(surviving_policies == emp_action_val);
        
        if isempty(actual_policy_idx)
            % If SPM pruned this policy, its probability is practically zero
            prob = eps;
        else
            prob = mdp_solved.P(actual_policy_idx);
        end
        
        % Accumulate log-likelihood with lapse rate
        L = L + log(prob * 0.98 + 0.02);
    end
end
