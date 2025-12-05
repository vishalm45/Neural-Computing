clear; close all; clc;

%% Initialise save directory and figure counter
save_dir = 'C:\Users\Vishal\Documents\Masters\Neural';
if ~exist(save_dir, 'dir')
    mkdir(save_dir);
end
fprintf('Saving figures to: %s\n', save_dir);

%% PART 1A: Leaky Integrate-and-Fire (LIF) SINGLE NEURON MODEL
% Baseline parameters
tau_m = 10;            % ms, membrane time constant
R = 1;                 % MOhm, membrane resistance
V_rest = -65;          % mV, resting membrane potential
V_th = -55;            % mV, spike threshold
V_reset = -70;         % mV, reset potential after spike
refractory_period = 5; % ms
dt = 0.05;              % ms, time step
T = 100;               % ms, total simulation time
t = 0:dt:T;            % time vector
I_values = [5, 10, 20];% nA, input current values to vary
Vth_values = [V_th, -60]; % mV, thresholds

fig1 = figure('Name', 'Part 1A: LIF Neuron - Membrane Potential and Spike Train', 'Position',[100 100 1200 800]);

for i_th = 1:length(Vth_values)
    for i_I = 1:length(I_values)
        I = I_values(i_I);
        Vth_cur = Vth_values(i_th);
        
        V = V_rest*ones(size(t));
        spike_train = zeros(size(t));
        last_spike_time = -Inf;
        
        for k = 2:length(t)
            if t(k) - last_spike_time <= refractory_period
                V(k) = V_reset; % neuron is in refractory period
            else
                dV = (-(V(k-1) - V_rest) + R*I)/tau_m*dt;
                V(k) = V(k-1) + dV;
                if V(k) >= Vth_cur
                    spike_train(k) = 1;
                    V(k) = V_reset;
                    last_spike_time = t(k);
                end
            end
        end
        
        subplot(length(Vth_values), length(I_values)*2, (i_th-1)*length(I_values)*2 + (i_I-1)*2 + 1);
        plot(t, V, 'b', 'LineWidth', 1.5);
        ylim([-80 40]);
        xlabel('Time (ms)');
        ylabel('Membrane Potential (mV)');
        title(sprintf('I = %.1fnA, V_{th} = %dmV', I, Vth_cur));
        grid on;
        
        subplot(length(Vth_values), length(I_values)*2, (i_th-1)*length(I_values)*2 + (i_I-1)*2 + 2);
        stem(t, spike_train, 'r', 'Marker', 'none');
        xlim([0 T]);
        ylim([0 1.2]);
        xlabel('Time (ms)');
        ylabel('Spike');
        title('Spike Train');
        grid on;
        
        % Calculate and report firing rate
        spike_times = t(spike_train==1);
        if length(spike_times) > 1
            ISI = diff(spike_times);
            firing_rate = 1000/mean(ISI); % Hz
        elseif isempty(spike_times)
            firing_rate = 0;
        else
            firing_rate = 1000/(T - spike_times(1));
        end
        fprintf('LIF: I = %.1f nA, Vth = %d mV --> Firing rate: %.2f Hz\n', I, Vth_cur, firing_rate);
    end
end
save_figure(fig1, 'Part1A_LIF_Neuron_Parameter_Exploration');

%% PART 1B: Hodgkin-Huxley Model
Cm = 1;          % uF/cm^2
gNa = 120;       % mS/cm^2
gK = 36;         % mS/cm^2
gL = 0.3;        % mS/cm^2
ENa = 50;        % mV
EK = -77;        % mV
EL = -54.387;    % mV

dt = 0.01; T = 50; time = 0:dt:T;
I_pulse_amplitude = 10; I_pulse_duration = 1;
I = zeros(size(time)); I(time <= I_pulse_duration) = I_pulse_amplitude;

% Normal simulation
V = -65*ones(size(time)); m = zeros(size(time)); m(1) = 0.05;
h = zeros(size(time)); h(1) = 0.6; n = zeros(size(time)); n(1) = 0.32;

alpha_m = @(V) 0.1*(V+40)./(1-exp(-(V+40)/10));
beta_m = @(V) 4*exp(-(V+65)/18);
alpha_h = @(V) 0.07*exp(-(V+65)/20);
beta_h = @(V) 1./(1+exp(-(V+35)/10));
alpha_n = @(V) 0.01*(V+55)./(1-exp(-(V+55)/10));
beta_n = @(V) 0.125*exp(-(V+65)/80);

for i=1:length(time)-1
    Vm = V(i);
    am = alpha_m(Vm); bm = beta_m(Vm); ah = alpha_h(Vm); bh = beta_h(Vm);
    an = alpha_n(Vm); bn = beta_n(Vm);
    
    dm = am*(1-m(i)) - bm*m(i); dh = ah*(1-h(i)) - bh*h(i); dn = an*(1-n(i)) - bn*n(i);
    m(i+1) = m(i) + dt*dm; h(i+1) = h(i) + dt*dh; n(i+1) = n(i) + dt*dn;
    
    INa = gNa*m(i)^3*h(i)*(Vm-ENa); IK = gK*n(i)^4*(Vm-EK); IL = gL*(Vm-EL);
    dV = (I(i) - INa - IK - IL)/Cm;
    V(i+1) = Vm + dt*dV;
end

fig2 = figure('Name', 'Part 1B: HH Action Potential & Gating', 'Position',[100 100 1000 600]);
subplot(2,1,1); plot(time,V,'k','LineWidth',1.5); xlabel('Time (ms)'); ylabel('V (mV)'); title('Action Potential'); grid on;
subplot(2,1,2); plot(time,m,'b',time,h,'r',time,n,'g','LineWidth',1.2); xlabel('Time (ms)'); ylabel('Gating'); 
legend('m','h','n'); title('Gating Variables'); grid on;
save_figure(fig2, 'Part1B_HH_ActionPotential_Gating');

% Reduced Na conductance (50%)
gNa_red = gNa*0.25;
V_red = -65*ones(size(time)); m_red = m; h_red = h; n_red = n;
for i=1:length(time)-1
    Vm = V_red(i);
    am = alpha_m(Vm); bm = beta_m(Vm); ah = alpha_h(Vm); bh = beta_h(Vm);
    an = alpha_n(Vm); bn = beta_n(Vm);
    
    dm = am*(1-m_red(i)) - bm*m_red(i); dh = ah*(1-h_red(i)) - bh*h_red(i); 
    dn = an*(1-n_red(i)) - bn*n_red(i);
    m_red(i+1) = m_red(i) + dt*dm; h_red(i+1) = h_red(i) + dt*dh; n_red(i+1) = n_red(i) + dt*dn;
    
    INa = gNa_red*m_red(i)^3*h_red(i)*(Vm-ENa); IK = gK*n_red(i)^4*(Vm-EK); IL = gL*(Vm-EL);
    dV = (I(i) - INa - IK - IL)/Cm;
    V_red(i+1) = Vm + dt*dV;
end

fig3 = figure('Name', 'Part 1B: Reduced Na Conductance');
plot(time,V,'k','LineWidth',1.5); hold on; plot(time,V_red,'r--','LineWidth',1.5);
xlabel('Time (ms)'); ylabel('V (mV)'); legend('Normal','50% g_{Na}'); title('Na Channelopathy Effect'); grid on;
save_figure(fig3, 'Part1B_HH_Reduced_Na_Conductance');

%% PART 2: DENDRITES & CABLE THEORY
L = 500; diameter = 7; Ra = 150; Rm = 10000; Cm = 0.01e-6;
Nx = 150; dx = L/(Nx-1); lambda = 200; tau = 10;

T = 20; dt = 0.05; Nt = round(T/dt); t_cable = 0:dt:T;
V = -65*ones(Nx,1); V_history = zeros(Nx,Nt);

pulse_duration = 1; pulse_steps = round(pulse_duration/dt);
V(1:pulse_steps,1) = V(1:pulse_steps,1) + 20;

for t_idx = 1:Nt
    V_new = V;
    for x_idx = 2:Nx-1
        d2V_dx2 = (V(x_idx-1) - 2*V(x_idx) + V(x_idx+1))/dx^2;
        dV_dt   = (lambda^2)*d2V_dx2 - (V(x_idx) + 65)/tau;
        V_new(x_idx) = V(x_idx) + dV_dt*dt;
    end
    V = V_new;
    V_history(:,t_idx) = V;
end

fig4 = figure('Name', 'Part 2: Cable Equation');
time_points = round(linspace(1,Nt,5)); colors = jet(5);
hold on; for tp=1:5, plot((0:Nx-1)*L*1e4, V_history(:,time_points(tp)), 'Color', colors(tp,:), 'LineWidth',1.5); end
xlabel('Distance (\mum)'); ylabel('V (mV)'); title('Passive Dendrite Propagation');
legend(arrayfun(@(x)sprintf('t=%.1fms',x*dt),time_points,'un',0)); grid on;
save_figure(fig4, 'Part2_Cable_Equation_Propagation');

%% PART 3A: SMALL LIF NETWORK (5 neurons)
num_neurons = 5; dt_net = 0.1; T_net = 500; t_net = 0:dt_net:T_net;
W_exc = 3*(ones(num_neurons)-eye(num_neurons)); W_mix = W_exc; W_mix(3:4,1:2) = -3;

freq = 10; amplitude = 120; noise_sigma = 40;
tau_m_net = 10; R_net = 1; V_rest_net = -65; V_th_net = -65; V_reset_net = -70; refractory_net = 5;

V_exc = V_rest_net*ones(num_neurons,length(t_net)); V_mix = V_exc;
spikes_exc = zeros(num_neurons,length(t_net)); spikes_mix = spikes_exc;
last_spike_exc = -Inf(1,num_neurons); last_spike_mix = last_spike_exc;

Iinput = amplitude*sin(2*pi*freq*t_net/1000) + ...
          noise_sigma*randn(num_neurons,length(t_net)) + 30;  % +30 nA bias

for k=2:length(t_net)
    for n=1:num_neurons
        if t_net(k)-last_spike_exc(n)>refractory_net
            syn_input = sum(W_exc(n,:).*spikes_exc(:,k-1)');
            dV = (-(V_exc(n,k-1)-V_rest_net)+R_net*(Iinput(n,k)+syn_input))/tau_m_net*dt_net;
            V_exc(n,k) = V_exc(n,k-1)+dV;
            if V_exc(n,k)>=V_th_net, spikes_exc(n,k)=1; V_exc(n,k)=V_reset_net; last_spike_exc(n)=t_net(k); end
        else, V_exc(n,k)=V_reset_net; end
    end
end

for k=2:length(t_net)
    for n=1:num_neurons
        if t_net(k)-last_spike_mix(n)>refractory_net
            syn_input = sum(W_mix(n,:).*spikes_mix(:,k-1)');
            dV = (-(V_mix(n,k-1)-V_rest_net)+R_net*(Iinput(n,k)+syn_input))/tau_m_net*dt_net;
            V_mix(n,k) = V_mix(n,k-1)+dV;
            if V_mix(n,k)>=V_th_net, spikes_mix(n,k)=1; V_mix(n,k)=V_reset_net; last_spike_mix(n)=t_net(k); end
        else, V_mix(n,k)=V_reset_net; end
    end
end

fig5 = figure('Name','Part 3A: LIF Networks','Position',[100 100 1200 800]);
subplot(2,2,1); [st,nid]=find(spikes_exc); plot(st*dt_net,nid,'k.','MarkerSize',8); xlabel('Time (ms)'); ylabel('Neuron'); title('Excitatory Raster'); ylim([0 6]); grid on;
subplot(2,2,2); imagesc(corr(spikes_exc')); colorbar; title('Excitatory Corr Matrix'); xlabel('Neuron'); ylabel('Neuron');
subplot(2,2,3); [st,nid]=find(spikes_mix); plot(st*dt_net,nid,'r.','MarkerSize',8); xlabel('Time (ms)'); ylabel('Neuron'); title('Mixed Raster'); ylim([0 6]); grid on;
subplot(2,2,4); imagesc(corr(spikes_mix')); colorbar; title('Mixed Corr Matrix'); xlabel('Neuron'); ylabel('Neuron');
save_figure(fig5, 'Part3A_LIF_Network_Rasters_Correlation');

%% PART 3B: SYNAPTIC PLASTICITY LTP
learning_rate = 0.05; calcium_threshold = 0.0;
w = 0.5*ones(num_neurons); weights_history = zeros(num_neurons,num_neurons,length(t_net));

for time_idx=1:length(t_net)
    for pre=1:num_neurons
        for post=1:num_neurons
            if pre~=post
                calcium = 0.5*spikes_exc(pre,time_idx)*spikes_exc(post,time_idx);
                if calcium>calcium_threshold
                    w(pre,post) = min(w(pre,post)+learning_rate,2);
                end
            end
        end
    end
    weights_history(:,:,time_idx) = w;
end

fig6 = figure('Name','Part 3B: LTP Weights');
plot(squeeze(weights_history(1,2,:)),'LineWidth',2); xlabel('Time steps'); ylabel('Weight'); 
title('LTP: Neuron 1→2 Weight Evolution'); grid on;
save_figure(fig6, 'Part3B_LTP_Weight_Evolution');

%% PART 3C: COGNITIVE MODEL - Edge Detection
% 3x3 binary patterns
horizontal = [0 0 0;
              1 1 1;
              0 0 0];

vertical   = [0 1 0;
              0 1 0;
              0 1 0];

patterns = [horizontal(:), vertical(:)];  % 9 x 2

% Stronger initial feature detectors
W_cog = 10 * [ 1 1 1 0 0 0 -1 -1 -1;   % row 1: horizontal detector
              1 0 -1 1 0 -1 1 0 -1 ]; % row 2: vertical detector

plasticity_rate  = 0.05;
plasticity_normal = true;    % normal condition

% LIF-like parameters for detectors
num_outputs = 2;
V_rest_cog  = -65;
V_th_cog    = -65;           
V_reset_cog = -70;
tau_m_cog   = 10;
refr_cog    = 5;             % ms

T_cog   = 500;               % longer run
dt_cog  = 1;                 % ms
time_cog = 0:dt_cog:T_cog;

for pattern = 1:2
    V_cog   = V_rest_cog * ones(num_outputs,1);
    spikes_cog = zeros(num_outputs, length(time_cog));
    last_spike_cog = -Inf(1,num_outputs);

    for t_idx = 2:length(time_cog)
        I_syn = W_cog * patterns(:,pattern);  % constant drive from pattern
        for n = 1:num_outputs
            if time_cog(t_idx) - last_spike_cog(n) <= refr_cog
                V_cog(n) = V_reset_cog;
            else
                dV = (-(V_cog(n) - V_rest_cog) + I_syn(n))/tau_m_cog * dt_cog;
                V_cog(n) = V_cog(n) + dV;
                if V_cog(n) >= V_th_cog
                    spikes_cog(n,t_idx) = 1;
                    V_cog(n) = V_reset_cog;
                    last_spike_cog(n) = time_cog(t_idx);
                    if plasticity_normal
                        W_cog(n,:) = W_cog(n,:) + plasticity_rate * patterns(:,pattern)';
                    end
                end
            end
        end
    end

    fig_cog = figure('Name',sprintf('Part 3C: Pattern %d (Normal)',pattern),...
                     'Position',[200 200 600 400]);
    hold on;
    for n = 1:num_outputs
        st = time_cog(spikes_cog(n,:) == 1);
        plot(st, n*ones(size(st)), 'ks', 'MarkerSize', 8);
    end
    xlabel('Time (ms)'); ylabel('Detector');
    yticks(1:2); yticklabels({'Horizontal','Vertical'});
    if pattern == 1
        pattern_name = 'Horizontal';
    else
        pattern_name = 'Vertical';
    end
    title(sprintf('Edge Detection (Normal): %s Pattern', pattern_name));
    grid on;
    save_figure(fig_cog, sprintf('Part3C_EdgeDetection_Normal_Pattern%d',pattern));
end

% Disease condition: impaired plasticity and weaker weights
W_cog_disease = 2 * W_cog;     % weaker overall
plasticity_normal = false;

for pattern = 1:2
    V_cog   = V_rest_cog * ones(num_outputs,1);
    spikes_cog = zeros(num_outputs, length(time_cog));
    last_spike_cog = -Inf(1,num_outputs);

    for t_idx = 2:length(time_cog)
        I_syn = W_cog_disease * patterns(:,pattern);
        for n = 1:num_outputs
            if time_cog(t_idx) - last_spike_cog(n) <= refr_cog
                V_cog(n) = V_reset_cog;
            else
                dV = (-(V_cog(n) - V_rest_cog) + I_syn(n))/tau_m_cog * dt_cog;
                V_cog(n) = V_cog(n) + dV;
                if V_cog(n) >= V_th_cog
                    spikes_cog(n,t_idx) = 1;
                    V_cog(n) = V_reset_cog;
                    last_spike_cog(n) = time_cog(t_idx);
                    % no plasticity update in disease
                end
            end
        end
    end

    fig_cog_d = figure('Name',sprintf('Part 3C: Pattern %d (Disease)',pattern),...
                       'Position',[200 200 600 400]);
    hold on;
    for n = 1:num_outputs
        st = time_cog(spikes_cog(n,:) == 1);
        plot(st, n*ones(size(st)), 'rs', 'MarkerSize', 8);
    end
    xlabel('Time (ms)'); ylabel('Detector');
    yticks(1:2); yticklabels({'Horizontal','Vertical'});
    if pattern == 1
        pattern_name = 'Horizontal';
    else
        pattern_name = 'Vertical';
    end
    title(sprintf('Edge Detection (Disease): %s Pattern', pattern_name));
    grid on;
    save_figure(fig_cog_d, sprintf('Part3C_EdgeDetection_Disease_Pattern%d',pattern));
end

%% SAVING TO PNG HELPER FUNCTION
function filename = save_figure(fig_handle, description)
    persistent fig_count;
    if isempty(fig_count), fig_count = 1; end
    
    save_dir = 'C:\Users\Vishal\Documents\Masters\Neural';
    filename = sprintf('%s\\Assessment1_Figure_%02d_%s.png', save_dir, fig_count, strrep(description, ' ', '_'));
    saveas(fig_handle, filename);
    fprintf('Saved: %s\n', filename);
    fig_count = fig_count + 1;
end
