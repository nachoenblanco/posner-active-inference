function MDP = build_posner_covert_mdp(cue_val)
    if nargin < 1
        cue_val = 0.8; % Default cue precision if not specified
    end

    % POMDP with Epistemic Foraging (Covert Attention) for the Posner Task
    % States (Nf=3): Target [L, R], Attention [Center, L, R], Choice [Start, Chose L, Chose R]
    % Observations (No=3): Cue [Null, L, R], Target [Null, L, R], Feedback [Null, Correct, Incorrect]
    % Actions (Nu=3): Target [None], Eye [Wait, Look L, Look R], Hand [Wait, Press L, Press R]

    % Dimensions
    Nf = [2, 3, 3]; 
    No = [3, 3, 3];
    Nu = [1, 3, 3];

    % Priors (D)
    D{1} = [0.5; 0.5]; % Target L or R
    D{2} = [1; 0; 0];  % Attention starts at Center
    D{3} = [1; 0; 0];  % Choice starts at Start

    % Transitions (B)
    % B{1}: Target (Uncontrollable, remains stationary)
    B{1} = eye(2);
    
    % B{2}: Attention (Controlled by Nu(2))
    for i = 1:Nu(2)
        B{2}(:, :, i) = eye(3);
    end
    B{2}(:, :, 2) = [0 0 0; 1 1 1; 0 0 0]; % Look L
    B{2}(:, :, 3) = [0 0 0; 0 0 0; 1 1 1]; % Look R

    % B{3}: Choice (Controlled by Nu(3))
    for i = 1:Nu(3)
        B{3}(:, :, i) = eye(3);
    end
    B{3}(:, :, 2) = [0 0 0; 1 1 1; 0 0 0]; % Press L
    B{3}(:, :, 3) = [0 0 0; 0 0 0; 1 1 1]; % Press R

    % Likelihood (A)
    % A{1}: Cue -> Independent of attention and choice
    % Observation 1 = None, 2 = Cue L, 3 = Cue R
    A{1} = zeros(3, 2, 3, 3);
    for att = 1:3
        for ch = 1:3
            % p(Cue | Target)
            % 10% chance of missing the cue (None). The rest is split by cue_val
            A{1}(:, 1, att, ch) = [0.1; cue_val*0.9; (1-cue_val)*0.9]; % Target L -> Cue L vs Cue R
            A{1}(:, 2, att, ch) = [0.1; (1-cue_val)*0.9; cue_val*0.9]; % Target R -> Cue L vs Cue R
        end
    end

    % A{2}: Target -> DEPENDENT ON ATTENTION
    A{2} = zeros(3, 2, 3, 3);
    for target = 1:2
        for att = 1:3
            for ch = 1:3
                % Attentional Enhancement (Covert) - Ceiling Accuracy
                if (target == 1 && att == 2) || (target == 2 && att == 3)
                    p_targ = 0.999; % Attended (Enhanced Parafoveal)
                elseif att == 1
                    p_targ = 0.990; % Center (Baseline Parafoveal)
                else
                    p_targ = 0.900; % Opposite (Degraded Parafoveal, but still visible enough to avoid errors)
                end
                
                if target == 1
                    A{2}(:, target, att, ch) = [1-p_targ; p_targ; 0];
                else
                    A{2}(:, target, att, ch) = [1-p_targ; 0; p_targ];
                end
            end
        end
    end

    % A{3}: Feedback -> DEPENDENT ON TARGET AND CHOICE
    A{3} = zeros(3, 2, 3, 3);
    for target = 1:2
        for att = 1:3
            for ch = 1:3
                if ch == 1 % Start (No choice yet)
                    A{3}(:, target, att, ch) = [1; 0; 0]; % Null Feedback
                elseif (target == 1 && ch == 2) || (target == 2 && ch == 3)
                    A{3}(:, target, att, ch) = [0; 1; 0]; % Correct
                else
                    A{3}(:, target, att, ch) = [0; 0; 1]; % Incorrect
                end
            end
        end
    end

    % Costs and Preferences (C)
    C{1} = zeros(3, 1);
    C{2} = [0; 2; 2]; % Preference for seeing the target
    C{3} = [0; 2; -2]; % Mild preference for Correct, mild aversion to Incorrect

    % Pack
    MDP.A = A;
    MDP.B = B;
    MDP.C = C;
    MDP.D = D;
    MDP.Nf = Nf;
    MDP.No = No;
    MDP.Nu = Nu;
    
    % Allowable Policies (V) - Numeric Array [Nt x Np x Nf]
    % Nt = 2 (steps), Np = 4 (policies), Nf = 3 (factors)
    MDP.V = zeros(2, 4, 3);
    
    % Factor 1 (Target): Always uncontrollable (action 1)
    MDP.V(:, :, 1) = 1;
    
    % Factor 2 (Attention): Center -> Look L/R -> Stay
    MDP.V(:, 1, 2) = [2; 2]; % Policy 1: Look L
    MDP.V(:, 2, 2) = [2; 2]; % Policy 2: Look L
    MDP.V(:, 3, 2) = [3; 3]; % Policy 3: Look R
    MDP.V(:, 4, 2) = [3; 3]; % Policy 4: Look R
    
    % Factor 3 (Hand Choice): Start -> Start -> Press L/R
    MDP.V(:, 1, 3) = [1; 2]; % Policy 1: Press L
    MDP.V(:, 2, 3) = [1; 3]; % Policy 2: Press R
    MDP.V(:, 3, 3) = [1; 2]; % Policy 3: Press L
    MDP.V(:, 4, 3) = [1; 3]; % Policy 4: Press R
    
    % Default parameters
    MDP.alpha = 2;
    MDP.beta = 1;
end
