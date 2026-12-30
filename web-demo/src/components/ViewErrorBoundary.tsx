import { Component, type ErrorInfo, type ReactNode } from 'react'
import { AlertTriangle, RotateCcw } from 'lucide-react'

type Props = { children: ReactNode; onRecover: () => void }
type State = { error: Error | null }

export class ViewErrorBoundary extends Component<Props, State> {
  state: State = { error: null }

  static getDerivedStateFromError(error: Error): State {
    return { error }
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('Investigation Studio view failed to render.', error, info.componentStack)
  }

  private recover = () => {
    this.setState({ error: null })
    this.props.onRecover()
  }

  render() {
    if (this.state.error) {
      return <section className="view-error" role="alert">
        <AlertTriangle size={20} aria-hidden="true" />
        <div><h2>This recorded view could not be displayed</h2><p>{this.state.error.message || 'The view encountered an unexpected rendering error.'}</p></div>
        <button className="button-quiet" onClick={this.recover}><RotateCcw size={14} /> Return to Overview</button>
      </section>
    }
    return this.props.children
  }
}
