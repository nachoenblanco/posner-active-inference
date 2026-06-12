function MDP = build_posner_mdp()
% BUILD_POSNER_MDP Constructs the generative model matrices for the Covert Posner Task
% This function returns a single MDP structure.

    % 1. DIMENSIONS
    % States: [Target (2), Hand (3)]
    % Obs: [Cue (3), Target (3), Hand_Proprioception (3), Feedback (3)]
    Nf = [2 3]; 
    No = [3 3 3 3]; 
    Nu = [1 3];

    %==========================================================================
    % 2. D MATRIX (Priors over initial states)
    %==========================================================================
    MDP.D{1} = [0.5; 0.5]; % Target L, R
    MDP.D{2} = [1; 0; 0];  % Hand Wait

    %==========================================================================
    % 3. B MATRIX (State Transitions)
    %==========================================================================
    v = 0.05; 
    MDP.B{1} = zeros(2,2,1);
    MDP.B{1}(:,:,1) = [1-v, v; v, 1-v]; 

    MDP.B{2} = zeros(3,3,3);
    for u = 1:Nu(2)
        MDP.B{2}(u,:,u) = 1; 
    end

    %==========================================================================
    % 4. A MATRIX (Likelihood mapping)
    %==========================================================================
    zeta = 0.85; 

    MDP.A{1} = zeros(No(1), Nf(1), Nf(2));
    MDP.A{2} = zeros(No(2), Nf(1), Nf(2));
    MDP.A{3} = zeros(No(3), Nf(1), Nf(2));
    MDP.A{4} = zeros(No(4), Nf(1), Nf(2));

    for f1 = 1:Nf(1) 
        for f2 = 1:Nf(2) 
            
            % A{1} - Cue 
            if f1 == 1 
                MDP.A{1}(:, f1, f2) = [0; zeta; 1-zeta];
            else
                MDP.A{1}(:, f1, f2) = [0; 1-zeta; zeta];
            end
            
            % A{2} - Target 
            if f1 == 1
                MDP.A{2}(:, f1, f2) = [0; 1; 0];
            else
                MDP.A{2}(:, f1, f2) = [0; 0; 1];
            end
            
            % A{3} - Hand Proprioception 
            MDP.A{3}(f2, f1, f2) = 1;
            
            % A{4} - Feedback
            if f2 == 1 % Waiting
                MDP.A{4}(:, f1, f2) = [1; 0; 0];
            elseif (f1 == 1 && f2 == 2) || (f1 == 2 && f2 == 3) % Correct
                MDP.A{4}(:, f1, f2) = [0; 1; 0];
            else % Error
                MDP.A{4}(:, f1, f2) = [0; 0; 1];
            end
        end
    end

    %==========================================================================
    % 5. C MATRIX (Preferences)
    %==========================================================================
    MDP.C{1} = zeros(No(1), 3); 
    MDP.C{2} = zeros(No(2), 3); 
    MDP.C{3} = zeros(No(3), 3); 

    % Feedback Preference
    MDP.C{4} = zeros(No(4), 3);
    rs = 2.0; 
    MDP.C{4}(:, 3) = [0; rs; -rs]; % Wants correct at t=3

    %==========================================================================
    % 6. ACTIONS / POLICIES (V Matrix)
    %==========================================================================
    % T=3, so actions are taken at t=1 and t=2.
    % We define 2 policies explicitly:
    % Policy 1: Wait (1), then Press Z (2)
    % Policy 2: Wait (1), then Press M (3)
    MDP.V = zeros(2, 2, 2); 

    % Policy 1
    MDP.V(:, 1, 1) = [1; 1]; % Target is uncontrollable
    MDP.V(:, 1, 2) = [1; 2]; % Wait -> Z

    % Policy 2
    MDP.V(:, 2, 1) = [1; 1]; 
    MDP.V(:, 2, 2) = [1; 3]; % Wait -> M
    
    MDP.T = 3; 
    
    % Precisions for action selection
    MDP.alpha = 1.0;
    MDP.beta = 0.1;
end
