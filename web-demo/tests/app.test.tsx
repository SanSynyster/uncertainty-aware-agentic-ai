import React from 'react'
import { fireEvent, render, screen, within, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import App from '../src/App'
import { ViewErrorBoundary } from '../src/components/ViewErrorBoundary'

beforeEach(() => { location.hash = '#/overview' })

describe('static studio interactions', () => {
  it('navigates to a recorded Veyra replay and exposes actual outcome and replay controls', async () => {
    render(<App />)
    fireEvent.click(await screen.findByRole('button', { name: /Explore investigation/i }))
    expect(await screen.findByText('Investigation timeline')).toBeInTheDocument()
    expect(screen.queryByText('Ardent Observatory')).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Replay events' })).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Skip to result' }))
    expect(screen.getByText(/REPLAY STEP 05/)).toBeInTheDocument()
    expect(screen.getByText('Ardent Observatory')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Open evidence E9' })).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Reset' }))
    expect(screen.getByText(/REPLAY STEP 01 \/ 05/)).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Replay events' }))
    expect(screen.getByRole('button', { name: 'Pause replay' })).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Pause replay' }))
    expect(screen.getByRole('button', { name: 'Replay events' })).toBeInTheDocument()
  })
  it('switches to W-3 and shows only its unavailable recorded result', async () => {
    render(<App />)
    fireEvent.click(await screen.findByRole('button', { name: /Explore investigation/i }))
    fireEvent.change(screen.getAllByLabelText('RECORDED SCENARIO')[0], { target: { value: 'w3' } })
    expect((await screen.findAllByText('What battery diagnostic was recorded for sensor W-3?')).length).toBeGreaterThan(0)
    expect(screen.getByText('Result not revealed yet')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Skip to result' }))
    expect(screen.getByText(/The fictional corpus does not establish a battery diagnostic for sensor W-3/)).toBeInTheDocument()
    expect(screen.getByLabelText('RECORDED STRATEGY')).toBeDisabled()
  })
  it('renders evidence-chain and comparison views from the same records', async () => {
    render(<App />)
    fireEvent.click(await screen.findByRole('button', { name: /Compare recorded strategies/i }))
    expect(screen.getAllByText('Initial-only').length).toBeGreaterThan(0)
    expect(screen.getAllByText('Ordinary continuation').length).toBeGreaterThan(0)
    expect(screen.getAllByText('Entity-conditioned').length).toBeGreaterThan(0)
    fireEvent.click(within(screen.getByRole('navigation', { name: 'Main navigation' })).getByRole('button', { name: 'Evidence' }))
    expect(await screen.findByText('Available chain · citation boundary shown')).toBeInTheDocument()
    expect(screen.getByText('E9 · acquired · reader-visible · cited')).toBeInTheDocument()
    expect(screen.getByText('Cited in accepted answer: E9 only')).toBeInTheDocument()
  })
  it('shows requirement coverage as an assessment and keeps separate diagnostic state', async () => {
    render(<App />)
    fireEvent.click(within(screen.getByRole('navigation', { name: 'Main navigation' })).getByRole('button', { name: 'Uncertainty Lab' }))
    await waitFor(() => expect(screen.getByText('2 supported · 2 unsupported')).toBeInTheDocument())
    expect(screen.getByText('2 supported · 2 unsupported')).toBeInTheDocument()
    expect(screen.getByText('Not answer confidence')).toBeInTheDocument()
    expect(screen.getByText('4 total model calls = 2 reader calls + 2 assessment calls')).toBeInTheDocument()
    expect(screen.getByText('Operations used: Unavailable (not reported separately in export)')).toBeInTheDocument()
    expect(document.querySelector('.resource-meter:nth-child(3) b')?.textContent).toMatch(/6\s*\/\s*12/)
    expect(screen.getAllByRole('button', { name: /Open evidence fiction-route-001/ })).toHaveLength(2)
    expect(screen.getByRole('button', { name: /Open evidence fiction-route-010/ })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Open evidence fiction-route-002/ })).toBeInTheDocument()
  })
  it('routes both diagnostic trace links to the ten-event diagnostic record and restores standard trace identity', async () => {
    render(<App />)
    const nav = within(screen.getByRole('navigation', { name: 'Main navigation' }))
    fireEvent.click(nav.getByRole('button', { name: 'Uncertainty Lab' }))
    fireEvent.click(await screen.findByRole('button', { name: /Inspect all 10 ordered events/ }))
    expect(await screen.findByText('Requirement diagnostic export')).toBeInTheDocument()
    expect(screen.getByText('10 ordered records')).toBeInTheDocument()
    expect(screen.getByText(/4 calls · 2,198 tokens · 56.61 s/)).toBeInTheDocument()
    expect(document.querySelectorAll('.trace-event')).toHaveLength(10)
    expect(Array.from(document.querySelectorAll('.trace-event')).map(row=>row.getAttribute('data-event-type'))).toEqual(['tool_call','decision','adaptive_retrieval_detail','model_call','model_call','model_call','tool_call','decision','adaptive_retrieval_detail','model_call'])
    fireEvent.click(screen.getByText('Inspect complete recorded result JSON'))
    expect(screen.getAllByText(/budget_tool_calls_used/).length).toBeGreaterThan(0)

    fireEvent.click(nav.getByRole('button', { name: 'Execution Trace' }))
    expect(await screen.findByText('Investigation comparison export')).toBeInTheDocument()
    expect(screen.getByText('5 ordered records')).toBeInTheDocument()
    expect(screen.getByText(/1 call · 732 tokens · 11.92 s/)).toBeInTheDocument()

    fireEvent.click(nav.getByRole('button', { name: 'Uncertainty Lab' }))
    fireEvent.click(await screen.findByRole('button', { name: /Execution trace/ }))
    expect(await screen.findByText('Requirement diagnostic export')).toBeInTheDocument()
    expect(screen.getByText('10 ordered records')).toBeInTheDocument()
  })

  it('keeps W-3 aliases separate from accepted answer citations in evidence detail', async () => {
    render(<App />)
    fireEvent.click(await screen.findByRole('button', { name: /Explore investigation/i }))
    fireEvent.change(screen.getAllByLabelText('RECORDED SCENARIO')[0], { target: { value: 'w3' } })
    fireEvent.click(screen.getByRole('button', { name: 'Skip to result' }))
    expect(screen.getByText('Candidate citation aliases')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Open evidence E1' }))
    expect(await screen.findByText('Candidate alias · E1')).toBeInTheDocument()
    expect(screen.getAllByText('Candidate alias').length).toBeGreaterThan(0)
    expect(screen.queryByText('Cited by operationally accepted answer')).not.toBeInTheDocument()
  })

  it('clears search and citation filters when an evidence selection changes records', async () => {
    render(<App />)
    const nav = within(screen.getByRole('navigation', { name: 'Main navigation' }))
    fireEvent.click(nav.getByRole('button', { name: 'Evidence' }))
    const search = await screen.findByRole('textbox', { name: 'Search evidence' })
    fireEvent.change(search, { target: { value: 'never matches this record' } })
    fireEvent.change(screen.getByLabelText('Citation status'), { target: { value: 'accepted' } })
    expect(screen.getByText('No evidence matches those filters.')).toBeInTheDocument()
    fireEvent.change(screen.getByLabelText('RECORDED SCENARIO'), { target: { value: 'w3' } })
    expect(screen.getByRole('textbox', { name: 'Search evidence' })).toHaveValue('')
    expect(screen.getByLabelText('Citation status')).toHaveValue('all')
    expect(screen.getByText('8 of 8 evidence records')).toBeInTheDocument()
  })

})


describe('navigation continuity', () => {
  it('mounts a directly loaded hash route as the standard trace record', async () => {
    location.hash = '#/trace'
    render(<App />)
    expect(await screen.findByText('Investigation comparison export')).toBeInTheDocument()
    expect(screen.getByText('5 ordered records')).toBeInTheDocument()
  })
  it('opens every primary view and returns to the recorded investigation replay', async () => {
    render(<App />)
    const nav = within(screen.getByRole('navigation', { name: 'Main navigation' }))
    for (const name of ['Investigate','Evidence','Execution Trace','Compare','Uncertainty Lab','Research Results','Overview']) {
      fireEvent.click(nav.getByRole('button', { name: new RegExp(name) }))
      await waitFor(() => expect(nav.getByRole('button', { name: new RegExp(name) })).toHaveAttribute('aria-current','page'))
    }
    fireEvent.click(nav.getByRole('button', { name: /Investigate/ }))
    expect(await screen.findByText('Investigation timeline')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Replay events' })).toBeInTheDocument()
  })
  it('keeps diagnostic evidence links in the diagnostic evidence view', async () => {
    render(<App />)
    fireEvent.click(within(screen.getByRole('navigation', { name: 'Main navigation' })).getByRole('button', { name: 'Uncertainty Lab' }))
    fireEvent.click((await screen.findAllByRole('button', { name: /Open evidence fiction-route-001/ }))[0])
    expect((await screen.findAllByText('fiction-route-001')).length).toBeGreaterThan(0)
    expect(screen.getByText(/does not name the observatory/)).toBeInTheDocument()
    fireEvent.click(within(screen.getByRole('navigation', { name: 'Main navigation' })).getByRole('button', { name: 'Evidence' }))
    expect(await screen.findByText('Veyra comparison export')).toBeInTheDocument()
    expect(screen.getByText('11 acquired passages')).toBeInTheDocument()
  })
})


describe('view error recovery', () => {
  it('shows the rendering error and returns to the overview recovery action', () => {
    const onRecover = vi.fn()
    const BrokenView = () => { throw new Error('fixture rendering failure') }
    const errorSpy = vi.spyOn(console, 'error').mockImplementation(() => undefined)
    render(<ViewErrorBoundary onRecover={onRecover}><BrokenView /></ViewErrorBoundary>)
    expect(screen.getByRole('alert')).toHaveTextContent('fixture rendering failure')
    fireEvent.click(screen.getByRole('button', { name: /Return to Overview/ }))
    expect(onRecover).toHaveBeenCalledOnce()
    errorSpy.mockRestore()
  })
})
