param location string = resourceGroup().location
param appName string = 'rsge-scoring-api'
param containerImage string
param databaseUrl string = ''
@secure()
param rsgeApiKey string = ''

resource env 'Microsoft.App/managedEnvironments@2023-05-01' = {
  name: '${appName}-env'
  location: location
  properties: {}
}

resource containerApp 'Microsoft.App/containerApps@2023-05-01' = {
  name: appName
  location: location
  properties: {
    managedEnvironmentId: env.id
    configuration: {
      ingress: {
        external: true
        targetPort: 5000
      }
      secrets: [
        { name: 'rsge-api-key', value: rsgeApiKey }
      ]
    }
    template: {
      containers: [
        {
          name: appName
          image: containerImage
          resources: {
            cpu: json('0.5')
            memory: '1Gi'
          }
          env: [
            { name: 'DATABASE_URL', value: databaseUrl }
            { name: 'RSGE_API_KEY', secretRef: 'rsge-api-key' }
            { name: 'RSGE_RATE_LIMIT_PER_MIN', value: '120' }
          ]
          probes: [
            {
              type: 'Readiness'
              httpGet: {
                path: '/health'
                port: 5000
              }
              periodSeconds: 30
            }
          ]
        }
      ]
      scale: {
        minReplicas: 1
        maxReplicas: 3
      }
    }
  }
}

output fqdn string = containerApp.properties.configuration.ingress.fqdn
