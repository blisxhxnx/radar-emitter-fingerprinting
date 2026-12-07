%% =========================================================
% ADVANCED DFS-BASED RADAR EMITTER FINGERPRINTING
% Research-Grade Simulation (Toolbox-Free Core)
% =========================================================
clear; close all; clc;

rng(1); % Reproducibility

%% ================= PARAMETERS =================
N = 512;                      % Samples per signal
n = 0:N-1;
numEmitters = 8;              % Number of radar devices
numHarmonics = 20;            % DFS harmonics used
numTrials = 50;               % Monte Carlo runs per SNR
SNR_values = [20 15 10 5 0];  % SNR sweep
trainRatio = 0.6;             % Train/Test split

baseFreq = 20;                % Base frequency

%% ================= EMITTER HARDWARE MODEL =================
emitters = struct();

for e = 1:numEmitters
    
    emitters(e).ampDist = 0.05 + 0.1*rand;      % AM distortion
    emitters(e).phaseNoise = 0.01 + 0.03*rand;  % Phase noise level
    emitters(e).freqOffset = 0.001*randn;       % Frequency offset
    emitters(e).IQgain = 0.9 + 0.2*rand;        % I/Q imbalance gain
    emitters(e).IQphase = 0.05*randn;           % I/Q phase mismatch
    emitters(e).PAalpha = 0.02 + 0.05*rand;     % PA nonlinearity
    emitters(e).jitter = 0.5*rand;              % Timing jitter
    
end

%% ================= FUNCTION: SIGNAL GENERATION =================
generateSignal = @(em) ...
    (1 + em.ampDist*sin(2*pi*3*n/N)) .* ...
    sin(2*pi*(baseFreq+em.freqOffset)*n/N + ...
    em.phaseNoise*randn(1,N));

%% ================= FUNCTION: ADD IMPAIRMENTS =================
function x = applyHardware(x, em, n, N)
    
    % I/Q imbalance
    I = x;
    Q = imag(hilbert(x));
    Q = em.IQgain * Q;
    x = real((I + 1j*Q)*exp(1j*em.IQphase));
    
    % PA nonlinearity
    x = x + em.PAalpha * x.^3;
    
    % Timing jitter
    jittered = n + em.jitter*randn(size(n));
    x = interp1(n, x, jittered, 'linear', 'extrap');
end

%% ================= FUNCTION: MANUAL DFS =================
function a = manualDFS(x,N)
    a = zeros(1,N);
    for k = 0:N-1
        for m = 0:N-1
            a(k+1) = a(k+1) + x(m+1)*exp(-1j*2*pi*k*m/N);
        end
    end
    a = a/N;
end

%% ================= EXPERIMENT =================
accuracy_vs_SNR = zeros(size(SNR_values));

for s = 1:length(SNR_values)
    
    SNR = SNR_values(s);
    features = [];
    labels = [];
    
    for trial = 1:numTrials
        
        for e = 1:numEmitters
            
            % Generate clean signal
            x = generateSignal(emitters(e));
            x = applyHardware(x, emitters(e), n, N);
            
            % Add AWGN
            signalPower = mean(x.^2);
            noisePower = signalPower / (10^(SNR/10));
            x = x + sqrt(noisePower)*randn(size(x));
            
            % DFS
            a = manualDFS(x,N);
            
            % Feature extraction (ignore DC)
            feat = abs(a(2:numHarmonics+1));
            
            % Normalize
            feat = feat / norm(feat);
            
            features = [features; feat];
            labels = [labels; e];
            
        end
    end
    
    %% ================= TRAIN / TEST SPLIT =================
    totalSamples = size(features,1);
    idx = randperm(totalSamples);
    
    trainCount = round(trainRatio*totalSamples);
    
    trainIdx = idx(1:trainCount);
    testIdx  = idx(trainCount+1:end);
    
    Xtrain = features(trainIdx,:);
    Ytrain = labels(trainIdx);
    
    Xtest = features(testIdx,:);
    Ytest = labels(testIdx);
    
    %% ================= k-NN CLASSIFIER =================
    correct = 0;
    
    for i = 1:length(Ytest)
        
        distances = sum((Xtrain - Xtest(i,:)).^2,2);
        [~,minIdx] = min(distances);
        pred = Ytrain(minIdx);
        
        if pred == Ytest(i)
            correct = correct + 1;
        end
    end
    
    accuracy_vs_SNR(s) = 100 * correct / length(Ytest);
    
    fprintf('SNR = %d dB | Accuracy = %.2f %%\n', SNR, accuracy_vs_SNR(s));
    
end

%% ================= ACCURACY PLOT =================
figure;
plot(SNR_values, accuracy_vs_SNR, '-o','LineWidth',2);
grid on;
xlabel('SNR (dB)');
ylabel('Identification Accuracy (%)');
title('Emitter Identification Accuracy vs SNR');

%% ================= CONFUSION MATRIX AT BEST SNR =================
% Re-run at highest SNR for confusion matrix

SNR = SNR_values(1);
features = [];
labels = [];

for trial = 1:numTrials
    for e = 1:numEmitters
        x = generateSignal(emitters(e));
        x = applyHardware(x, emitters(e), n, N);
        signalPower = mean(x.^2);
        noisePower = signalPower / (10^(SNR/10));
        x = x + sqrt(noisePower)*randn(size(x));
        a = manualDFS(x,N);
        feat = abs(a(2:numHarmonics+1));
        feat = feat / norm(feat);
        features = [features; feat];
        labels = [labels; e];
    end
end

trainCount = round(trainRatio*size(features,1));
Xtrain = features(1:trainCount,:);
Ytrain = labels(1:trainCount);
Xtest  = features(trainCount+1:end,:);
Ytest  = labels(trainCount+1:end);

predictions = zeros(size(Ytest));

for i = 1:length(Ytest)
    distances = sum((Xtrain - Xtest(i,:)).^2,2);
    [~,minIdx] = min(distances);
    predictions(i) = Ytrain(minIdx);
end

confMat = zeros(numEmitters);

for i = 1:length(Ytest)
    confMat(Ytest(i), predictions(i)) = ...
        confMat(Ytest(i), predictions(i)) + 1;
end

figure;
imagesc(confMat);
colorbar;
xlabel('Predicted');
ylabel('True');
title('Confusion Matrix');
%% ================= FEATURE DISTRIBUTION (PCA VISUALIZATION) =================
% Reduce features to 2D using PCA (manual SVD)

X = features - mean(features);

[U,S,V] = svd(X','econ');
X_reduced = X * U(:,1:2);

figure;
gscatter(X_reduced(:,1), X_reduced(:,2), labels);
grid on;
xlabel('Principal Component 1');
ylabel('Principal Component 2');
title('Feature Space Distribution (PCA Projection)');
%% ================= FINGERPRINT COMPARISON =================
figure;
hold on;

for e = 1:min(4,numEmitters)
    x = generateSignal(emitters(e));
    x = applyHardware(x, emitters(e), n, N);
    a = manualDFS(x,N);
    feat = abs(a(2:numHarmonics+1));
    plot(feat);
end

grid on;
xlabel('Harmonic Index');
ylabel('Magnitude');
title('DFS Harmonic Fingerprints of Different Emitters');
legend('Emitter 1','Emitter 2','Emitter 3','Emitter 4');
%% ================= ACCURACY vs HARMONIC COUNT =================
harmonicSweep = 5:5:40;
acc_harm = zeros(size(harmonicSweep));

for h = 1:length(harmonicSweep)
    
    H = harmonicSweep(h);
    features = [];
    labels = [];
    
    for e = 1:numEmitters
        x = generateSignal(emitters(e));
        x = applyHardware(x, emitters(e), n, N);
        a = manualDFS(x,N);
        feat = abs(a(2:H+1));
        feat = feat / norm(feat);
        features = [features; feat];
        labels = [labels; e];
    end
    
    % Simple leave-one-out accuracy
    correct = 0;
    for i = 1:numEmitters
        test = features(i,:);
        train = features;
        train(i,:) = [];
        lab = labels;
        lab(i) = [];
        
        distances = sum((train - test).^2,2);
        [~,minIdx] = min(distances);
        if lab(minIdx) == labels(i)
            correct = correct + 1;
        end
    end
    
    acc_harm(h) = 100*correct/numEmitters;
end

figure;
plot(harmonicSweep, acc_harm, '-o','LineWidth',2);
grid on;
xlabel('Number of Harmonics');
ylabel('Accuracy (%)');
title('Identification Accuracy vs Feature Dimension');
%% ================= DISTANCE ANALYSIS =================
intra = [];
inter = [];

for i = 1:size(features,1)
    for j = i+1:size(features,1)
        d = norm(features(i,:) - features(j,:));
        if labels(i) == labels(j)
            intra = [intra d];
        else
            inter = [inter d];
        end
    end
end

figure;
histogram(intra,20);
hold on;
histogram(inter,20);
legend('Intra-class','Inter-class');
title('Distance Distribution');
xlabel('Euclidean Distance');
ylabel('Count');
grid on;
%% ================= SPECTRUM COMPARISON =================
figure;

for e = 1:3
    x = generateSignal(emitters(e));
    x = applyHardware(x, emitters(e), n, N);
    Xfft = abs(fft(x)/N);
    plot(Xfft(1:100));
    hold on;
end

xlabel('Frequency Bin');
ylabel('Magnitude');
title('Spectrum Variation Across Emitters');
grid on;
legend('Emitter 1','Emitter 2','Emitter 3');