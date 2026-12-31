"""Pipeline feature specs, the reference Jenkinsfile renderer and the request phrasings.

The reference is rendered from the spec, so every feature the request asks for is known exactly and the checker can
test for it. A *template* is one request phrasing; splits are made on phrasings.
"""

from __future__ import annotations

import random

from pydantic import BaseModel, Field

TOOLCHAINS: dict[str, dict[str, str]] = {
    "maven": {
        "image": "maven:3.9-eclipse-temurin-17",
        "build": "mvn -B -DskipTests package",
        "test": "mvn -B test",
        "lang": "Java (Maven)",
    },
    "gradle": {
        "image": "gradle:8.10-jdk21",
        "build": "gradle build -x test",
        "test": "gradle test",
        "lang": "Java (Gradle)",
    },
    "node": {"image": "node:20-alpine", "build": "npm ci && npm run build", "test": "npm test", "lang": "Node.js"},
    "python": {
        "image": "python:3.12-slim",
        "build": "pip install -r requirements.txt",
        "test": "pytest -q",
        "lang": "Python",
    },
    "go": {"image": "golang:1.23", "build": "go build ./...", "test": "go test ./...", "lang": "Go"},
}
KANIKO = "gcr.io/kaniko-project/executor:v1.23.2-debug"


class PipelineSpec(BaseModel):
    app: str
    toolchain: str
    docker_push: bool  # build and push an image with kaniko
    registry: str = "registry.example.com"
    credentials_id: str | None = None  # registry credentials for the push
    deploy: bool = False  # kubectl rollout with try/catch and rollback
    retry: int = Field(ge=1, le=5)
    retry_stage: str = "Test"
    timeout_min: int = Field(ge=5, le=120)
    email: str
    email_on: str = "failure"  # failure | always
    parallel_tests: bool = False
    branch_only: str | None = None  # deploy only on this branch

    @property
    def stages(self) -> list[str]:
        out = ["Checkout", "Build", "Test"]
        if self.docker_push:
            out.append("Image")
        if self.deploy:
            out.append("Deploy")
        return out


def sample_spec(rng: random.Random) -> PipelineSpec:
    app = rng.choice(
        (
            "orders-api",
            "billing-service",
            "web-frontend",
            "inventory",
            "notifier",
            "search-indexer",
            "auth-gateway",
            "report-worker",
        )
    )
    push = rng.random() < 0.7
    deploy = push and rng.random() < 0.6
    return PipelineSpec(
        app=app,
        toolchain=rng.choice(list(TOOLCHAINS)),
        docker_push=push,
        credentials_id=rng.choice(("registry-creds", "harbor-robot", "docker-hub")) if push else None,
        deploy=deploy,
        retry=rng.choice((2, 3, 4)),
        retry_stage=rng.choice(("Build", "Test")),
        timeout_min=rng.choice((15, 20, 30, 45, 60)),
        email=rng.choice(
            ("dev-team@example.com", "ci-alerts@example.com", "platform@example.org", f"{app}-owners@example.com")
        ),
        email_on=rng.choice(("failure", "always")),
        parallel_tests=rng.random() < 0.35,
        branch_only=rng.choice(("main", "release")) if deploy and rng.random() < 0.6 else None,
    )


def render(spec: PipelineSpec) -> str:
    tc = TOOLCHAINS[spec.toolchain]
    containers = [f"  - name: build\n    image: {tc['image']}\n    command: ['sleep']\n    args: ['infinity']"]
    if spec.docker_push:
        containers.append(f"  - name: kaniko\n    image: {KANIKO}\n    command: ['sleep']\n    args: ['infinity']")
    if spec.deploy:
        containers.append(
            "  - name: kubectl\n    image: bitnami/kubectl:1.31\n    command: ['sleep']\n    args: ['infinity']"
        )
    pod = "\n".join(containers)
    image = f"{spec.registry}/{spec.app}:${{env.BUILD_NUMBER}}"

    def retried(cmd: str, stage: str) -> str:
        return (
            f"retry({spec.retry}) {{\n            sh '{cmd}'\n          }}"
            if stage == spec.retry_stage
            else f"sh '{cmd}'"
        )

    if spec.parallel_tests:
        test_stage = f"""    stage('Test') {{
      parallel {{
        stage('Unit') {{
          steps {{
            container('build') {{
              {retried(tc["test"], "Test")}
            }}
          }}
        }}
        stage('Lint') {{
          steps {{
            container('build') {{
              sh 'echo lint'
            }}
          }}
        }}
      }}
    }}"""
    else:
        test_stage = f"""    stage('Test') {{
      steps {{
        container('build') {{
          {retried(tc["test"], "Test")}
        }}
      }}
    }}"""
    stages = [
        """    stage('Checkout') {
      steps {
        checkout scm
      }
    }""",
        f"""    stage('Build') {{
      steps {{
        container('build') {{
          {retried(tc["build"], "Build")}
        }}
      }}
    }}""",
        test_stage,
    ]
    if spec.docker_push:
        stages.append(f"""    stage('Image') {{
      steps {{
        container('kaniko') {{
          withCredentials([usernamePassword(credentialsId: '{spec.credentials_id}', usernameVariable: 'REG_USER', \
passwordVariable: 'REG_PASS')]) {{
            sh "/kaniko/executor --context . --destination {image}"
          }}
        }}
      }}
    }}""")
    if spec.deploy:
        when = f"\n      when {{\n        branch '{spec.branch_only}'\n      }}" if spec.branch_only else ""
        stages.append(f"""    stage('Deploy') {{{when}
      steps {{
        container('kubectl') {{
          script {{
            try {{
              sh "kubectl set image deployment/{spec.app} {spec.app}={image}"
              sh 'kubectl rollout status deployment/{spec.app} --timeout=120s'
            }} catch (err) {{
              sh 'kubectl rollout undo deployment/{spec.app}'
              throw err
            }}
          }}
        }}
      }}
    }}""")
    stage_text = "\n".join(stages)
    return f"""pipeline {{
  agent {{
    kubernetes {{
      defaultContainer 'build'
      yaml '''
apiVersion: v1
kind: Pod
spec:
  containers:
{pod}
'''
    }}
  }}
  options {{
    timeout(time: {spec.timeout_min}, unit: 'MINUTES')
  }}
  stages {{
{stage_text}
  }}
  post {{
    {spec.email_on} {{
      mail to: '{spec.email}', subject: "${{env.JOB_NAME}} #${{env.BUILD_NUMBER}}: ${{currentBuild.currentResult}}", \
body: "See ${{env.BUILD_URL}}"
    }}
  }}
}}
"""


def _features(spec: PipelineSpec) -> list[str]:
    tc = TOOLCHAINS[spec.toolchain]
    out = [f"build and test the {tc['lang']} app {spec.app} in a {tc['image']} container"]
    if spec.parallel_tests:
        out.append("run unit tests and lint in parallel")
    if spec.docker_push:
        out.append(
            f"build the image with kaniko and push it to {spec.registry}/{spec.app} using the "
            f"'{spec.credentials_id}' credentials"
        )
    if spec.deploy:
        dep = f"roll it out to the {spec.app} deployment with kubectl, rolling back if the rollout fails"
        if spec.branch_only:
            dep += f", only on the {spec.branch_only} branch"
        out.append(dep)
    out.append(f"retry the {spec.retry_stage.lower()} step {spec.retry} times")
    out.append(f"time out the whole build after {spec.timeout_min} minutes")
    when = "if the build fails" if spec.email_on == "failure" else "after every build"
    out.append(f"email {spec.email} {when}")
    return out


PHRASINGS: tuple[str, ...] = (
    "Write a declarative Jenkinsfile that runs on a Kubernetes pod agent. It should: {bullets}",
    "I need a Jenkins pipeline (declarative, Kubernetes agent) to {inline}.",
    "Jenkinsfile please. Requirements:\n{dashes}",
    "Create a CI pipeline for Jenkins with a kubernetes pod template. Steps: {inline}.",
    "Can you give me a declarative pipeline that will {inline}? Use a pod agent on Kubernetes.",
    "Pipeline request for {app}:\n{dashes}\nAgent: Kubernetes pod. Declarative syntax.",
    "Generate a Jenkinsfile (declarative) using the kubernetes plugin agent. Needs to {inline}.",
    "Our team wants Jenkins to {inline}. Please write the declarative Jenkinsfile with a Kubernetes pod agent.",
    "Declarative Jenkins pipeline, k8s pod agent:\n{numbered}",
    "Set up Jenkins CI for {app}: {inline}. Declarative pipeline, agent is a Kubernetes pod.",
)


def request_text(spec: PipelineSpec, phrasing: int) -> str:
    feats = _features(spec)
    return PHRASINGS[phrasing].format(
        app=spec.app,
        bullets="; ".join(feats) + ".",
        inline=", ".join(feats[:-1]) + " and " + feats[-1],
        dashes="\n".join(f"- {f}" for f in feats),
        numbered="\n".join(f"{i}. {f}" for i, f in enumerate(feats, 1)),
    )
