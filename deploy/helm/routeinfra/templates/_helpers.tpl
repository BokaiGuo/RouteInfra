{{- define "routeinfra.name" -}}
routeinfra
{{- end -}}

{{- define "routeinfra.serviceAccountName" -}}
{{- if .Values.serviceAccount.create -}}
{{- default "routeinfra" .Values.serviceAccount.name -}}
{{- else -}}
{{- default "default" .Values.serviceAccount.name -}}
{{- end -}}
{{- end -}}
