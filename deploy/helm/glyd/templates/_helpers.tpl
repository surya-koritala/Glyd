{{/* The release's name, cut to what a Kubernetes name may be. */}}
{{- define "glyd.fullname" -}}
{{- if contains .Chart.Name .Release.Name -}}
{{- .Release.Name | trunc 63 | trimSuffix "-" -}}
{{- else -}}
{{- printf "%s-%s" .Release.Name .Chart.Name | trunc 63 | trimSuffix "-" -}}
{{- end -}}
{{- end -}}

{{- define "glyd.selectorLabels" -}}
app.kubernetes.io/name: {{ .Chart.Name }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}

{{- define "glyd.labels" -}}
{{ include "glyd.selectorLabels" . }}
app.kubernetes.io/version: {{ include "glyd.tag" . | trunc 63 | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" }}
{{- end -}}

{{- define "glyd.tag" -}}
{{- default .Chart.AppVersion .Values.image.tag -}}
{{- end -}}

{{/* What the chart refuses, in words, before anything is applied. */}}
{{- define "glyd.check" -}}
{{- if not .Values.model.name -}}
{{- fail "model.name: name the model to serve (a catalog name such as granite4.2:3b, ORG/NAME:LEVEL, or a directory under the cache volume)" -}}
{{- end -}}
{{- if and (not .Values.apiKey.secretName) (not .Values.insecureNoAuth) -}}
{{- fail "apiKey.secretName: the server listens on the pod's address, which needs an API key: name the Secret that holds it (kubectl create secret generic glyd-key --from-literal=key=...), or set insecureNoAuth=true for a server with no key" -}}
{{- end -}}
{{- if and .Values.apiKey.secretName .Values.insecureNoAuth -}}
{{- fail "apiKey.secretName and insecureNoAuth: give one of them" -}}
{{- end -}}
{{- if and .Values.leaderWorkerSet.enabled (ne (int .Values.leaderWorkerSet.size) 1) -}}
{{- fail "leaderWorkerSet.size: a group is one pod today (Glyd runs a model instance in one process on one node); a group of several nodes waits for glyd cluster (M4)" -}}
{{- end -}}
{{- if and .Values.tls.clientCA.secretName (not .Values.tls.secretName) -}}
{{- fail "tls.clientCA.secretName: client certificates need the server's own (tls.secretName)" -}}
{{- end -}}
{{- if not (has .Values.tls.clientAuth (list "off" "optional" "required")) -}}
{{- fail "tls.clientAuth: off, optional or required" -}}
{{- end -}}
{{- if and .Values.probes.deep.enabled .Values.tls.secretName -}}
{{- fail "probes.deep.enabled: the deep probe asks over plain HTTP in the pod, which a server with TLS does not answer; leave it off with TLS (the step watchdog, where the release has it, ends a hung server itself)" -}}
{{- end -}}
{{- if not (has .Values.cache.type (list "persistentVolumeClaim" "existingClaim" "hostPath" "emptyDir")) -}}
{{- fail "cache.type: persistentVolumeClaim, existingClaim, hostPath or emptyDir" -}}
{{- end -}}
{{- if and (eq .Values.cache.type "existingClaim") (not .Values.cache.existingClaim) -}}
{{- fail "cache.existingClaim: name the claim (cache.type is existingClaim)" -}}
{{- end -}}
{{- if and (eq .Values.cache.type "hostPath") (not .Values.cache.hostPath) -}}
{{- fail "cache.hostPath: name the node's directory (cache.type is hostPath)" -}}
{{- end -}}
{{- if and .Values.metrics.serviceMonitor.enabled .Values.tls.secretName (not .Values.metrics.serviceMonitor.tlsConfig) -}}
{{- fail "metrics.serviceMonitor.tlsConfig: with TLS on, say how Prometheus checks the server's certificate (ca from a Secret, serverName; a client certificate where tls.clientAuth is required); the chart weakens no check" -}}
{{- end -}}
{{- with .Values.llmd -}}
{{- if and .enabled .networkPolicy.enabled (not .networkPolicy.from) -}}
{{- fail "llmd.networkPolicy.from: name the router's pods, the only ones that may read the cache's events (they carry the tokens of every prompt in the cache, and their sockets have no authentication): [{podSelector: {matchLabels: {llm-d-router-gateway: RELEASE-epp}}}]; or set llmd.networkPolicy.enabled=false where something else keeps those ports closed" -}}
{{- end -}}
{{- if and .enabled (or (eq (int .eventsPort) (int .replayPort)) (has (int $.Values.server.port) (list (int .eventsPort) (int .replayPort)))) -}}
{{- fail "llmd.eventsPort and llmd.replayPort: a port of its own for each, beside server.port" -}}
{{- end -}}
{{- end -}}
{{- with .Values.autoscaling -}}
{{- if .enabled -}}
{{- if not (has .engine (list "keda" "hpa")) -}}
{{- fail "autoscaling.engine: keda or hpa" -}}
{{- end -}}
{{- if and .scaleToZero.enabled (ne .engine "keda") -}}
{{- fail "autoscaling.scaleToZero: scale to zero needs KEDA and its HTTP add-on (engine keda); an HPA keeps one replica at least" -}}
{{- end -}}
{{- if and .scaleToZero.enabled (not .scaleToZero.hosts) -}}
{{- fail "autoscaling.scaleToZero.hosts: name the Host names clients send through the add-on's interceptor" -}}
{{- end -}}
{{- if and (not .scaleToZero.enabled) (lt (int .minReplicas) 1) -}}
{{- fail "autoscaling.minReplicas: 1 at least (scaleToZero.enabled makes the floor 0)" -}}
{{- end -}}
{{- if lt (int .maxReplicas) (max 1 (int .minReplicas)) -}}
{{- fail "autoscaling.maxReplicas: at least minReplicas, and 1" -}}
{{- end -}}
{{- if and (eq .engine "hpa") (not (kindIs "invalid" .targets.ttftP90Seconds)) -}}
{{- fail "autoscaling.targets.ttftP90Seconds: a quantile of the service is not a pod's metric: KEDA only (engine keda)" -}}
{{- end -}}
{{- $any := false -}}
{{- range $k, $v := .targets -}}{{- if not (kindIs "invalid" $v) -}}{{- $any = true -}}{{- end -}}{{- end -}}
{{- if not $any -}}
{{- fail "autoscaling.targets: give one signal at least" -}}
{{- end -}}
{{- end -}}
{{- end -}}
{{- end -}}

{{/* A probe's handler: HTTP GET of PATH (HTTPS with TLS on), or a TCP check where client certificates are required. */}}
{{- define "glyd.weightsAddress" -}}
{{- $scheme := ternary "https" "http" (not (empty .Values.tls.secretName)) -}}
{{- $name := include "glyd.fullname" . -}}
{{- $all := list -}}
{{- range $after := list (printf ".%s.svc" .Release.Namespace) (printf ".%s" .Release.Namespace) (printf ".%s.svc.cluster.local" .Release.Namespace) "" -}}
{{- $all = append $all (printf "%s://%s%s:%d" $scheme $name $after (int $.Values.service.port)) -}}
{{- end -}}
{{- join "," $all -}}
{{- end -}}

{{- define "glyd.probe" -}}
{{- $v := .root.Values -}}
{{- if and $v.tls.secretName $v.tls.clientCA.secretName (eq $v.tls.clientAuth "required") -}}
tcpSocket:
  port: http
{{- else -}}
httpGet:
  path: {{ .path }}
  port: http
  scheme: {{ ternary "HTTPS" "HTTP" (not (empty $v.tls.secretName)) }}
{{- end -}}
{{- end -}}

{{/* The pod: one container, `glyd serve MODEL` on 0.0.0.0, its cache, its key and its probes. The Deployment's and the LeaderWorkerSet's. */}}
{{- define "glyd.podTemplate" -}}
{{- $v := .Values -}}
metadata:
  labels:
    {{- include "glyd.selectorLabels" . | nindent 4 }}
    {{- if $v.llmd.enabled }}
    llm-d.ai/engine-type: glyd
    {{- end }}
    {{- with $v.podLabels }}
    {{- toYaml . | nindent 4 }}
    {{- end }}
  {{- with $v.podAnnotations }}
  annotations:
    {{- toYaml . | nindent 4 }}
  {{- end }}
spec:
  # (the server reads nothing of the Kubernetes API)
  automountServiceAccountToken: false
  enableServiceLinks: false
  terminationGracePeriodSeconds: {{ add $v.server.drainTimeoutSeconds $v.server.preStopSleepSeconds 15 }}
  {{- with $v.imagePullSecrets }}
  imagePullSecrets:
    {{- toYaml . | nindent 4 }}
  {{- end }}
  {{- with $v.gpu.runtimeClassName }}
  runtimeClassName: {{ . }}
  {{- end }}
  {{- with $v.priorityClassName }}
  priorityClassName: {{ . }}
  {{- end }}
  securityContext:
    {{- toYaml $v.podSecurityContext | nindent 4 }}
  containers:
    - name: glyd
      image: "{{ $v.image.repository }}:{{ include "glyd.tag" . }}"
      imagePullPolicy: {{ $v.image.pullPolicy }}
      args:
        - serve
        - {{ $v.model.name | quote }}
        - --host
        - 0.0.0.0
        - --port
        - {{ $v.server.port | quote }}
        - --drain-timeout
        - {{ $v.server.drainTimeoutSeconds | quote }}
        {{- if gt (int $v.model.context) 0 }}
        - --ctx
        - {{ $v.model.context | quote }}
        {{- end }}
        {{- if gt (int $v.model.users) 0 }}
        - --users
        - {{ $v.model.users | quote }}
        {{- end }}
        {{- if eq (int $v.gpu.count) 0 }}
        - --device
        - cpu
        {{- end }}
        {{- if $v.model.acceptSteps }}
        - --yes
        {{- end }}
        {{- if $v.insecureNoAuth }}
        - --insecure-no-auth
        {{- end }}
        {{- if $v.server.accessLog }}
        - --access-log
        {{- end }}
        {{- if and (not (kindIs "invalid" $v.server.hostMarginGiB)) (dig "limits" "memory" "" $v.resources) }}
        - --host-margin
        - {{ $v.server.hostMarginGiB | quote }}
        {{- end }}
        {{- if $v.tls.secretName }}
        - --tls-cert
        - /etc/glyd/tls/tls.crt
        - --tls-key
        - /etc/glyd/tls/tls.key
        {{- if $v.tls.clientCA.secretName }}
        - --tls-client-ca
        - /etc/glyd/client-ca/{{ $v.tls.clientCA.key }}
        - --tls-client-auth
        - {{ $v.tls.clientAuth }}
        {{- end }}
        {{- end }}
        {{- if $v.llmd.enabled }}
        - --kv-events-zmq
        - tcp://*:{{ $v.llmd.eventsPort }}
        - --kv-events-replay
        - tcp://*:{{ $v.llmd.replayPort }}
        {{- if $v.apiKey.secretName }}
        - --metrics-no-auth
        {{- end }}
        {{- end }}
        {{- range $v.server.extraArgs }}
        - {{ . | quote }}
        {{- end }}
      env:
        # (the Service's names: a server that shares its model's files, --share-weights in server.extraArgs, gives them to one that asks for it by a name of its own alone)
        - name: GLYD_WEIGHTS_ADDRESS
          value: {{ include "glyd.weightsAddress" . | quote }}
        {{- if $v.llmd.enabled }}
        # (the cache's events on, under the topic kv@POD_IP@MODEL)
        - name: GLYD_ENGINE_KV_EVENTS
          value: "1"
        - name: POD_IP
          valueFrom:
            fieldRef:
              fieldPath: status.podIP
        {{- end }}
        {{- if $v.apiKey.secretName }}
        - name: GLYD_API_KEY
          valueFrom:
            secretKeyRef:
              name: {{ $v.apiKey.secretName }}
              key: {{ $v.apiKey.secretKey }}
        {{- end }}
        {{- if $v.hubToken.secretName }}
        - name: HF_TOKEN
          valueFrom:
            secretKeyRef:
              name: {{ $v.hubToken.secretName }}
              key: {{ $v.hubToken.secretKey }}
        {{- end }}
        {{- with $v.server.extraEnv }}
        {{- toYaml . | nindent 8 }}
        {{- end }}
      ports:
        - name: http
          containerPort: {{ $v.server.port }}
          protocol: TCP
        {{- if $v.llmd.enabled }}
        - name: kv-events
          containerPort: {{ $v.llmd.eventsPort }}
          protocol: TCP
        - name: kv-replay
          containerPort: {{ $v.llmd.replayPort }}
          protocol: TCP
        {{- end }}
      startupProbe:
        {{- include "glyd.probe" (dict "root" . "path" "/health") | nindent 8 }}
        periodSeconds: {{ $v.probes.startup.periodSeconds }}
        failureThreshold: {{ $v.probes.startup.failureThreshold }}
      readinessProbe:
        {{- include "glyd.probe" (dict "root" . "path" "/ready") | nindent 8 }}
        periodSeconds: {{ $v.probes.readiness.periodSeconds }}
        failureThreshold: {{ $v.probes.readiness.failureThreshold }}
      livenessProbe:
        {{- if $v.probes.deep.enabled }}
        # (GET /health_generate on loopback: one token through the model; the key from the environment where there is one)
        exec:
          command:
            - bash
            - -c
            - >-
              a="X-Glyd-Probe: deep"; [ -z "$GLYD_API_KEY" ] || a="Authorization: Bearer $GLYD_API_KEY";
              exec 3<>/dev/tcp/127.0.0.1/{{ $v.server.port }} &&
              printf 'GET /health_generate HTTP/1.1\r\nHost: localhost\r\n%s\r\nConnection: close\r\n\r\n' "$a" >&3 &&
              head -n 1 <&3 | grep -q ' 200 '
        timeoutSeconds: {{ $v.probes.deep.timeoutSeconds }}
        periodSeconds: {{ $v.probes.deep.periodSeconds }}
        failureThreshold: {{ $v.probes.deep.failureThreshold }}
        {{- else }}
        {{- include "glyd.probe" (dict "root" . "path" "/health") | nindent 8 }}
        periodSeconds: {{ $v.probes.liveness.periodSeconds }}
        failureThreshold: {{ $v.probes.liveness.failureThreshold }}
        {{- end }}
      {{- if gt (int $v.server.preStopSleepSeconds) 0 }}
      lifecycle:
        # (the pod keeps serving while the Service takes it out of its endpoints; then the kubelet's SIGTERM starts the drain)
        preStop:
          sleep:
            seconds: {{ $v.server.preStopSleepSeconds }}
      {{- end }}
      resources:
        {{- $res := deepCopy $v.resources }}
        {{- if gt (int $v.gpu.count) 0 }}
        {{- $_ := set $res "limits" (merge (dict $v.gpu.resourceName (int $v.gpu.count)) (default (dict) $res.limits)) }}
        {{- end }}
        {{- toYaml $res | nindent 8 }}
      securityContext:
        {{- toYaml $v.securityContext | nindent 8 }}
      volumeMounts:
        - name: cache
          mountPath: /home/glyd/.cache
        - name: tmp
          mountPath: /tmp
        {{- if $v.tls.secretName }}
        - name: tls
          mountPath: /etc/glyd/tls
          readOnly: true
        {{- if $v.tls.clientCA.secretName }}
        - name: client-ca
          mountPath: /etc/glyd/client-ca
          readOnly: true
        {{- end }}
        {{- end }}
  volumes:
    - name: cache
      {{- if eq $v.cache.type "persistentVolumeClaim" }}
      persistentVolumeClaim:
        claimName: {{ include "glyd.fullname" . }}-cache
      {{- else if eq $v.cache.type "existingClaim" }}
      persistentVolumeClaim:
        claimName: {{ $v.cache.existingClaim }}
      {{- else if eq $v.cache.type "hostPath" }}
      hostPath:
        path: {{ $v.cache.hostPath }}
        type: DirectoryOrCreate
      {{- else }}
      emptyDir: {}
      {{- end }}
    - name: tmp
      emptyDir: {}
    {{- if $v.tls.secretName }}
    - name: tls
      secret:
        secretName: {{ $v.tls.secretName }}
    {{- if $v.tls.clientCA.secretName }}
    - name: client-ca
      secret:
        secretName: {{ $v.tls.clientCA.secretName }}
    {{- end }}
    {{- end }}
  {{- with $v.nodeSelector }}
  nodeSelector:
    {{- toYaml . | nindent 4 }}
  {{- end }}
  {{- if gt (int $v.gpu.count) 0 }}
  {{- with $v.tolerations }}
  tolerations:
    {{- toYaml . | nindent 4 }}
  {{- end }}
  {{- end }}
  {{- with $v.affinity }}
  affinity:
    {{- toYaml . | nindent 4 }}
  {{- end }}
  {{- with $v.topologySpreadConstraints }}
  topologySpreadConstraints:
    {{- toYaml . | nindent 4 }}
  {{- end }}
{{- end -}}
